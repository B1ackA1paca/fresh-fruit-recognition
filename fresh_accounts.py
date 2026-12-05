"""Fresh accounts, saved runs and share settings, independent of inference."""

import csv
import hashlib
import io
import json
import logging
import os
import re
import secrets
import sqlite3
import time
import unicodedata
from contextlib import contextmanager
from http.cookies import CookieError, SimpleCookie
from threading import BoundedSemaphore
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image


SESSION_AGE = 30 * 24 * 60 * 60
COOKIE = "__Host-fresh_session"
MAX_RESULTS = 100
MAX_IMAGE_BYTES = 512 * 1024
MAX_RESULT_BYTES = 2 * MAX_IMAGE_BYTES + 32 * 1024
AUTH_WINDOW = 10 * 60
PASSWORD_WORK = BoundedSemaphore(2)
SCHEMA = """
CREATE TABLE IF NOT EXISTS accounts (
    id INTEGER PRIMARY KEY,
    username TEXT NOT NULL UNIQUE,
    password_hash BLOB NOT NULL,
    salt BLOB NOT NULL,
    sharing INTEGER NOT NULL DEFAULT 0 CHECK(sharing IN (0,1)),
    created INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    digest BLOB PRIMARY KEY,
    account_id INTEGER NOT NULL REFERENCES accounts ON DELETE CASCADE,
    expires INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS sessions_account ON sessions(account_id);
CREATE TABLE IF NOT EXISTS auth_attempts (
    throttle_key TEXT PRIMARY KEY,
    attempts INTEGER NOT NULL,
    expires INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS results (
    id TEXT NOT NULL,
    account_id INTEGER NOT NULL REFERENCES accounts ON DELETE CASCADE,
    kind TEXT NOT NULL CHECK(kind IN ('photo','video','live')),
    mode TEXT NOT NULL CHECK(mode IN ('boxes','masks')),
    title TEXT NOT NULL,
    counts TEXT NOT NULL,
    targets TEXT NOT NULL,
    shown TEXT NOT NULL,
    detections TEXT NOT NULL DEFAULT '[]',
    nutrition TEXT NOT NULL DEFAULT 'null',
    created INTEGER NOT NULL,
    original BLOB NOT NULL,
    marked BLOB,
    PRIMARY KEY (account_id, id),
    UNIQUE(id)
);
CREATE INDEX IF NOT EXISTS results_recent ON results(created DESC, id DESC);
CREATE INDEX IF NOT EXISTS results_account_recent ON results(account_id, created DESC, id DESC);
"""


class AccountError(Exception):
    def __init__(self, status, code):
        super().__init__(code)
        self.status = status
        self.code = code


def password_digest(password, salt):
    if not PASSWORD_WORK.acquire(timeout=3):
        raise AccountError(429, "tryLater")
    try:
        return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**17, r=8, p=1, maxmem=192 * 1024 * 1024, dklen=32)
    finally:
        PASSWORD_WORK.release()


def session_digest(token):
    return hashlib.sha256(token.encode("ascii")).digest()


def session_cookie(token="", max_age=SESSION_AGE):
    return f"{COOKIE}={token}; Path=/; Max-Age={max_age}; Secure; HttpOnly; SameSite=Lax"


def cookie_token(header):
    try:
        morsel = SimpleCookie(header).get(COOKIE)
    except CookieError:
        return ""
    return morsel.value if morsel and re.fullmatch(r"[A-Za-z0-9_-]{43}", morsel.value) else ""


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def count_map(value, minimum):
    if not isinstance(value, dict) or len(value) > 80:
        raise AccountError(400, "invalidResult")
    for name, count in value.items():
        if (not 1 <= len(name) <= 64 or name.strip() != name
                or not any(char.isalpha() for char in name)
                or not all(char.isalpha() or char.isdigit() or unicodedata.category(char).startswith("M") or char in " -_()" for char in name)
                or type(count) is not int or not minimum <= count <= 99999):
            raise AccountError(400, "invalidResult")
    return value


def saved_detections(value):
    if not isinstance(value, list) or len(value) > 100:
        raise ValueError
    result = []
    for entry in value:
        name, confidence, box = entry["class"], entry["confidence"], entry["box"]
        if (not isinstance(name, str) or type(confidence) not in (int, float) or not 0 <= confidence <= 1
                or not isinstance(box, list) or len(box) != 4
                or not all(type(point) in (int, float) and 0 <= point <= 1 for point in box)
                or box[2] <= box[0] or box[3] <= box[1]):
            raise ValueError
        count_map({name: 1}, 1)
        result.append({"class": name, "confidence": confidence, "box": box})
    return result


def saved_nutrition(value):
    if value is None:
        return None
    keys = ("grams", "kcal", "protein", "fat", "carbs")
    if (not isinstance(value, dict) or value.get("mode") not in ("estimate", "manual", "dish")
            or any(type(value.get(key)) not in (int, float) or not 0 <= value[key] < float("inf") for key in keys)):
        raise AccountError(400, "invalidResult")
    return {"mode": value["mode"], **{key: value[key] for key in keys}}


def clean_jpeg(data):
    if not data or len(data) > MAX_IMAGE_BYTES:
        raise AccountError(400, "invalidImage")
    try:
        with Image.open(io.BytesIO(data), formats=("JPEG",)) as photo:
            if max(photo.size) > 1280:
                raise AccountError(400, "invalidImage")
            rgb = photo.convert("RGB")
            for quality in (83, 64, 46, 32):
                output = io.BytesIO()
                rgb.save(output, "JPEG", quality=quality)
                if output.tell() <= MAX_IMAGE_BYTES:
                    return output.getvalue()
    except (OSError, ValueError, Image.DecompressionBombError):
        raise AccountError(400, "invalidImage") from None
    raise AccountError(400, "invalidImage")


class FreshAccounts:
    def __init__(self, path):
        self.path = path
        path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        descriptor = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
        os.close(descriptor)
        with self.database() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)
            db.execute("BEGIN IMMEDIATE")
            columns = {column["name"] for column in db.execute("PRAGMA table_info(results)")}
            for name in ("shown", "detections"):
                if name not in columns:
                    db.execute(f"ALTER TABLE results ADD COLUMN {name} TEXT NOT NULL DEFAULT '[]'")
            if "nutrition" not in columns:
                db.execute("ALTER TABLE results ADD COLUMN nutrition TEXT NOT NULL DEFAULT 'null'")

    @contextmanager
    def database(self):
        db = sqlite3.connect(self.path, timeout=8)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def account(self, token):
        if not token:
            return None
        with self.database() as db:
            return db.execute(
                "SELECT a.id, a.username, a.sharing FROM accounts a JOIN sessions s ON a.id=s.account_id "
                "WHERE s.digest=? AND s.expires>?", (session_digest(token), int(time.time()))
            ).fetchone()

    @staticmethod
    def user(account):
        return {"username": account["username"], "sharing": bool(account["sharing"])}

    @staticmethod
    def new_session(db, account_id, previous=""):
        now = int(time.time())
        token = secrets.token_urlsafe(32)
        db.execute("DELETE FROM sessions WHERE expires<=?", (now,))
        if previous:
            db.execute("DELETE FROM sessions WHERE digest=?", (session_digest(previous),))
        db.execute("INSERT INTO sessions VALUES (?,?,?)", (session_digest(token), account_id, now + SESSION_AGE))
        return token

    def limit_authentication(self, username, address):
        now = int(time.time())
        exceeded = False
        with self.database() as db:
            db.execute("DELETE FROM auth_attempts WHERE expires<=?", (now,))
            for key, limit in ((f"address:{address}", 60), (f"account:{username}", 12)):
                row = db.execute(
                    "INSERT INTO auth_attempts VALUES (?,1,?) ON CONFLICT(throttle_key) "
                    "DO UPDATE SET attempts=attempts+1 RETURNING attempts", (key, now + AUTH_WINDOW)
                ).fetchone()
                if row["attempts"] > limit:
                    exceeded = True
        if exceeded:
            raise AccountError(429, "tryLater")

    def authenticate(self, body, previous, address, register):
        raw_name, password = body.get("username"), body.get("password")
        minimum = 12 if register else 1
        if (not isinstance(raw_name, str) or not re.fullmatch(r"[a-zA-Z0-9_.-]{3,30}", raw_name)
                or not isinstance(password, str) or not minimum <= len(password) <= 128):
            raise AccountError(400, "invalidCredentials" if register else "loginFailed")
        username = raw_name.lower()
        self.limit_authentication(username, address)
        if register:
            salt = secrets.token_bytes(16)
            digest = password_digest(password, salt)
            with self.database() as db:
                try:
                    account = db.execute(
                        "INSERT INTO accounts(username,password_hash,salt,created) VALUES (?,?,?,?) "
                        "RETURNING id,username,sharing", (username, digest, salt, int(time.time()))
                    ).fetchone()
                except sqlite3.IntegrityError:
                    raise AccountError(409, "usernameTaken") from None
                token = self.new_session(db, account["id"], previous)
        else:
            with self.database() as db:
                account = db.execute("SELECT * FROM accounts WHERE username=?", (username,)).fetchone()
            salt = account["salt"] if account else bytes(16)
            expected = account["password_hash"] if account else bytes(32)
            if not secrets.compare_digest(password_digest(password, salt), expected) or account is None:
                raise AccountError(401, "loginFailed")
            with self.database() as db:
                current = db.execute("SELECT password_hash FROM accounts WHERE id=?", (account["id"],)).fetchone()
                if not current or not secrets.compare_digest(current[0], expected):
                    raise AccountError(401, "loginFailed")
                token = self.new_session(db, account["id"], previous)
                db.execute("DELETE FROM auth_attempts WHERE throttle_key=?", (f"account:{username}",))
        return self.user(account), token

    def change_password(self, account, body, address):
        current, password = body.get("currentPassword"), body.get("password")
        if (not isinstance(current, str) or not 1 <= len(current) <= 128
                or not isinstance(password, str) or not 12 <= len(password) <= 128):
            raise AccountError(400, "invalidCredentials")
        self.limit_authentication(account["username"], address)
        with self.database() as db:
            saved = db.execute("SELECT password_hash,salt FROM accounts WHERE id=?", (account["id"],)).fetchone()
        if not secrets.compare_digest(password_digest(current, saved["salt"]), saved["password_hash"]):
            raise AccountError(401, "wrongPassword")
        salt = secrets.token_bytes(16)
        digest = password_digest(password, salt)
        with self.database() as db:
            updated = db.execute(
                "UPDATE accounts SET password_hash=?,salt=? WHERE id=? AND password_hash=?",
                (digest, salt, account["id"], saved["password_hash"])
            ).rowcount
            if not updated:
                raise AccountError(409, "tryLater")
            db.execute("DELETE FROM sessions WHERE account_id=?", (account["id"],))
            return self.new_session(db, account["id"])

    @staticmethod
    def metadata(row, public=False):
        file_root = f"/api/fresh/{'shared' if public else 'history'}/{row['id']}"
        counts = json.loads(row["counts"])
        targets = json.loads(row["targets"])
        if public:
            shown = set(json.loads(row["shown"]))
            counts = {name: count for name, count in counts.items() if name in shown}
            targets = {name: count for name, count in targets.items() if name in shown}
        result = {
            "id": row["id"], "kind": row["kind"], "mode": row["mode"], "counts": counts,
            "targets": targets, "created": row["created"], "image": f"{file_root}/image" if not public or row["has_marked"] else None,
        }
        if not public:
            result["title"] = row["title"]
            result["original"] = f"{file_root}/original"
            result["detections"] = json.loads(row["detections"])
            result["nutrition"] = json.loads(row["nutrition"])
        return result

    def save_result(self, account, data):
        header, separator, content = data.partition(b"\n")
        try:
            if not separator or len(header) > 16000:
                raise ValueError
            meta = json.loads(header)
            if not isinstance(meta, dict):
                raise ValueError
            result_id, kind, mode = meta["id"], meta["kind"], meta["mode"]
            title, original_size = meta["title"], meta["originalSize"]
            if (not isinstance(result_id, str) or not re.fullmatch(r"[a-f0-9]{32}", result_id)
                    or kind not in ("photo", "video", "live") or mode not in ("boxes", "masks")
                    or not isinstance(title, str)
                    or type(original_size) is not int or not 0 < original_size <= len(content)):
                raise ValueError
            title = "".join(char for char in title if not unicodedata.category(char).startswith("C")).strip()[:150].rstrip()
            counts = count_map(meta["counts"], 0)
            targets = count_map(meta["targets"], 1)
            detections = saved_detections(meta.get("detections", []))
            nutrition = saved_nutrition(meta.get("nutrition"))
            shown = meta["shown"]
            if not isinstance(shown, list) or len(shown) > 80 or any(not isinstance(name, str) or name not in counts for name in shown):
                raise ValueError
        except (ValueError, KeyError, TypeError, RecursionError):
            raise AccountError(400, "invalidResult") from None
        if "owner" in meta and meta["owner"] != account["username"]:
            raise AccountError(401, "signInRequired")
        account_id = account["id"]
        # A browser can save the same scene after switching accounts. History links use globally unique IDs.
        alternate_id = hashlib.sha256(f"{account_id}:{result_id}".encode("ascii")).hexdigest()[:32]
        find_existing = "SELECT id,kind,counts FROM results WHERE account_id=? AND id IN (?,?)"
        scene_ids = (account_id, result_id, alternate_id)
        fruitful_frame = kind in ("video", "live") and any(counts.values())

        def replaces_empty(row):
            return fruitful_frame and row["kind"] == kind and not any(json.loads(row["counts"]).values())

        with self.database() as db:
            existing = db.execute(find_existing, scene_ids).fetchone()
            if existing and not replaces_empty(existing):
                return {"id": existing["id"]}
        original = clean_jpeg(content[:original_size])
        marked = clean_jpeg(content[original_size:]) if original_size < len(content) else None
        details = (mode, title, json_bytes(counts), json_bytes(targets), json_bytes(shown), json_bytes(detections),
                   json_bytes(nutrition))
        with self.database() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute(find_existing, scene_ids).fetchone()
            if existing:
                if replaces_empty(existing):
                    db.execute(
                        "UPDATE results SET mode=?,title=?,counts=?,targets=?,shown=?,detections=?,nutrition=?,original=?,marked=? "
                        "WHERE account_id=? AND id=?",
                        (*details, original, marked, account_id, existing["id"]),
                    )
                return {"id": existing["id"]}
            size = db.execute("SELECT COUNT(*) FROM results WHERE account_id=?", (account_id,)).fetchone()[0]
            if size >= MAX_RESULTS:
                raise AccountError(409, "historyFull")
            if db.execute("SELECT 1 FROM results WHERE id=?", (result_id,)).fetchone():
                result_id = alternate_id
            db.execute(
                "INSERT INTO results(id,account_id,kind,mode,title,counts,targets,shown,detections,nutrition,created,original,marked) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (result_id, account_id, kind, *details, int(time.time()), original, marked),
            )
        return {"id": result_id}

    def list_results(self, account=None, *, viewer=None):
        fields = ("r.id,r.account_id,r.kind,r.mode,r.title,r.counts,r.targets,r.shown,r.detections,r.nutrition,r.created,"
                  "r.marked IS NOT NULL AS has_marked")
        with self.database() as db:
            if account is None:
                rows = db.execute(
                    f"SELECT {fields} FROM results r JOIN accounts a ON r.account_id=a.id "
                    "WHERE a.sharing=1 ORDER BY r.created DESC,r.id DESC LIMIT 100"
                ).fetchall()
            else:
                rows = db.execute(
                    f"SELECT {fields} FROM results r WHERE r.account_id=? ORDER BY r.created DESC,r.id DESC", (account["id"],)
                ).fetchall()
        results = []
        for row in rows:
            result = self.metadata(row, public=account is None)
            if account is None and viewer and row["kind"] == "video" and row["account_id"] == viewer["id"]:
                result["canDelete"] = True
            results.append(result)
        return results

    def result_image(self, result_id, original, account=None):
        field = "r.original" if original else "COALESCE(r.marked,r.original)" if account is not None else "r.marked"
        with self.database() as db:
            if account is None:
                image = db.execute(
                    f"SELECT {field} FROM results r JOIN accounts a ON r.account_id=a.id WHERE a.sharing=1 AND r.id=?", (result_id,)
                ).fetchone()
            else:
                image = db.execute(f"SELECT {field} FROM results r WHERE r.id=? AND r.account_id=?", (result_id, account["id"])).fetchone()
        if not image or image[0] is None:
            raise AccountError(404, "notFound")
        return image[0]

    def export(self, account):
        archive = io.BytesIO()
        csv_file = io.StringIO(newline="")
        writer = csv.writer(csv_file)
        writer.writerow(("result_id", "date_utc", "mode", "fruit", "planned", "actual", "difference"))
        metadata = []
        with self.database() as db, ZipFile(archive, "w", ZIP_DEFLATED, compresslevel=3) as bundle:
            for row in db.execute("SELECT * FROM results WHERE account_id=? ORDER BY created DESC,id DESC", (account["id"],)):
                item = self.metadata(row)
                folder = f"results/{item['id']}"
                bundle.writestr(f"{folder}/original.jpg", row["original"])
                if row["marked"]:
                    bundle.writestr(f"{folder}/result.jpg", row["marked"])
                item["original"] = f"{folder}/original.jpg"
                item["image"] = f"{folder}/result.jpg" if row["marked"] else item["original"]
                item["date"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(row["created"]))
                metadata.append(item)
                for name in sorted(item["counts"].keys() | item["targets"].keys()):
                    actual, target = item["counts"].get(name, 0), item["targets"].get(name)
                    writer.writerow((item["id"], item["date"], item["kind"], name, target, actual, actual - target if target is not None else ""))
            bundle.writestr("history.json", json_bytes(metadata))
            bundle.writestr("history.csv", csv_file.getvalue().encode("utf-8-sig"))
        return archive.getvalue()


def handle_account_api(handler, path):
    route = path.removeprefix("/api/fresh/")
    store = handler.server.accounts
    method = handler.command
    secure = handler.secure_origin()
    token = cookie_token(handler.headers.get("Cookie", "")) if secure else ""
    try:
        if method in ("POST", "DELETE") and not secure:
            raise AccountError(403, "httpsRequired")
        if method in ("POST", "DELETE") and (handler.headers.get("Origin") != secure or handler.headers.get("Sec-Fetch-Site") == "cross-site"):
            raise AccountError(403, "sameOriginRequired")
        if method == "GET" and route == "session":
            account = store.account(token)
            return handler.json_response(200, {"user": store.user(account) if account else None, "secure": bool(secure), "secureUrl": handler.public_https()})
        if method == "GET" and route == "shared":
            return handler.json_response(200, {"results": store.list_results(viewer=store.account(token))})
        match = re.fullmatch(r"(shared|history)/([a-f0-9]{32})(?:/(image|original|result\.json|nutrition))?", route)
        if method == "GET" and match and match[1] == "shared" and match[3] == "image":
            return handler.send_data(200, store.result_image(match[2], False), "image/jpeg")
        if method == "POST" and route in ("register", "login"):
            user, session = store.authenticate(handler.json_body(), token, handler.account_client(), route == "register")
            return handler.json_response(200, {"user": user}, session_cookie(session))

        account = store.account(token)
        if not account:
            raise AccountError(401, "signInRequired")
        if method == "POST" and route == "logout":
            with store.database() as db:
                db.execute("DELETE FROM sessions WHERE digest=?", (session_digest(token),))
            return handler.json_response(200, {"user": None}, session_cookie(max_age=0))
        if method == "POST" and route == "password":
            session = store.change_password(account, handler.json_body(), handler.account_client())
            return handler.json_response(200, {"user": store.user(account)}, session_cookie(session))
        if method == "POST" and route == "sharing":
            sharing = handler.json_body().get("sharing")
            if type(sharing) is not bool:
                raise AccountError(400, "invalidRequest")
            with store.database() as db:
                db.execute("UPDATE accounts SET sharing=? WHERE id=?", (sharing, account["id"]))
            return handler.json_response(200, {"user": {**store.user(account), "sharing": sharing}})
        if method == "GET" and route == "history":
            return handler.json_response(200, {"results": store.list_results(account)})
        if method == "POST" and route == "history":
            if handler.headers.get_content_type() != "application/octet-stream":
                raise AccountError(415, "invalidRequest")
            saved = store.save_result(account, handler.read_body(MAX_RESULT_BYTES))
            return handler.json_response(201, saved)
        if method == "DELETE" and route == "history/videos":
            if handler.json_body().get("owner") != account["username"]:
                raise AccountError(401, "signInRequired")
            with store.database() as db:
                deleted = db.execute("DELETE FROM results WHERE account_id=? AND kind='video'", (account["id"],)).rowcount
            return handler.json_response(200, {"deleted": deleted})
        if method == "GET" and route == "export":
            return handler.send_data(200, store.export(account), "application/zip", filename="fresh-history.zip")
        if method == "GET" and route == "export.json":
            return handler.send_data(200, json_bytes({"results": store.list_results(account)}),
                                     "application/json; charset=utf-8", filename="fresh-history.json")
        if match and match[1] == "history":
            if method == "POST" and match[3] == "nutrition":
                payload = handler.json_body()
                if payload.get("owner") != account["username"]:
                    raise AccountError(401, "signInRequired")
                nutrition = saved_nutrition(payload.get("nutrition"))
                with store.database() as db:
                    if not db.execute("UPDATE results SET nutrition=? WHERE id=? AND account_id=?",
                                      (json_bytes(nutrition), match[2], account["id"])).rowcount:
                        raise AccountError(404, "notFound")
                return handler.json_response(200, {"nutrition": nutrition})
            if method == "GET" and match[3] == "result.json":
                result = next((item for item in store.list_results(account) if item["id"] == match[2]), None)
                if result is None:
                    raise AccountError(404, "notFound")
                return handler.send_data(200, json_bytes(result), "application/json; charset=utf-8", filename="fresh-result.json")
            if method == "GET" and match[3] in ("image", "original"):
                return handler.send_data(200, store.result_image(match[2], match[3] == "original", account), "image/jpeg")
        if method == "DELETE" and match and not match[3]:
            query = "DELETE FROM results WHERE id=? AND account_id=?"
            if match[1] == "shared":
                query += " AND kind='video' AND EXISTS (SELECT 1 FROM accounts WHERE id=results.account_id AND sharing=1)"
            with store.database() as db:
                if not db.execute(query, (match[2], account["id"])).rowcount:
                    raise AccountError(404, "notFound")
            return handler.json_response(200, {"deleted": True})
        raise AccountError(404, "notFound")
    except AccountError as error:
        handler.close_connection = True
        return handler.json_response(error.status, {"error": error.code})
    except sqlite3.IntegrityError:
        return handler.json_response(409, {"error": "invalidResult"})
    except sqlite3.Error:
        logging.exception("Fresh database operation failed")
        return handler.json_response(503, {"error": "tryLater"})
    except UnicodeError:
        return handler.json_response(400, {"error": "invalidRequest"})
