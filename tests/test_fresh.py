import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import contextmanager
from functools import partial
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from random import Random
from threading import Thread
from zipfile import ZipFile

from PIL import Image

from fresh_accounts import MAX_IMAGE_BYTES, SCHEMA, FreshAccounts, clean_jpeg
from fresh_serve import FRONTEND, FreshPreview
from fruit_server import decode_photo
from fruit_submission import label_boxes, summarize


def image_bytes(format):
    target = io.BytesIO()
    Image.new("RGB", (40, 30), (10, 70, 120)).save(target, format)
    return target.getvalue()


@contextmanager
def account_server(database):
    handler = partial(FreshPreview, directory=str(FRONTEND))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        server.accounts = FreshAccounts(database)
        server.public_https = ""
        server.public_https_file = None
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join()


def request(port, route, *, method="GET", body=None, cookie="", mime="application/json"):
    connection = HTTPConnection("127.0.0.1", port, timeout=10)
    headers = {"Origin": f"http://127.0.0.1:{port}", "Cookie": cookie, "Content-Type": mime}
    try:
        connection.request(method, f"/api/fresh/{route}", body, headers)
        response = connection.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        connection.close()


class FreshTests(unittest.TestCase):
    def test_jpeg_and_png_decode(self):
        for format in ("JPEG", "PNG"):
            with self.subTest(format=format):
                self.assertEqual(decode_photo(image_bytes(format)).shape, (30, 40, 3))

    def test_save_restart_and_export(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "fresh.sqlite3"
            photo = image_bytes("JPEG")
            result_id = "a" * 32
            detection = {"class": "apple", "box": [0.1, 0.1, 0.3, 0.4], "confidence": 0.91}
            estimate = {"mode": "estimate", "grams": 182, "kcal": 94.64, "protein": .4732, "fat": .3094, "carbs": 25.1342}
            measured = {"mode": "dish", "grams": 100, "kcal": 52, "protein": .26, "fat": .17, "carbs": 13.81}
            record = {
                "id": result_id, "title": "sample.jpg", "kind": "photo", "mode": "boxes",
                "counts": {"apple": 1}, "targets": {}, "shown": ["apple"], "detections": [detection],
                "nutrition": estimate,
                "originalSize": len(photo),
            }
            payload = json.dumps(record).encode() + b"\n" + photo
            with account_server(database) as port:
                self.assertEqual(request(port, "export.json")[0], 401)
                registration = json.dumps({"username": "testuser", "password": "local-test-password"}).encode()
                status, headers, _ = request(port, "register", method="POST", body=registration)
                self.assertEqual(status, 200)
                cookie = headers["Set-Cookie"].split(";", 1)[0]
                for _ in range(2):
                    status, _, _ = request(port, "history", method="POST", body=payload,
                                           cookie=cookie, mime="application/octet-stream")
                    self.assertEqual(status, 201)
                _, _, body = request(port, "history", cookie=cookie)
                self.assertEqual(json.loads(body)["results"][0]["nutrition"], estimate)
                portion = json.dumps({"owner": "testuser", "nutrition": measured}).encode()
                status, _, _ = request(port, f"history/{result_id}/nutrition", method="POST", body=portion, cookie=cookie)
                self.assertEqual(status, 200)

            with account_server(database) as restarted:
                status, headers, body = request(restarted, "export.json", cookie=cookie)
                self.assertEqual(status, 200)
                self.assertIn("fresh-history.json", headers["Content-Disposition"])
                records = json.loads(body)["results"]
                self.assertEqual(len(records), 1)
                self.assertEqual(records[0]["detections"], [detection])
                self.assertEqual(records[0]["nutrition"], measured)
                self.assertGreater(records[0]["created"], 0)
                status, _, body = request(restarted, f"history/{result_id}/result.json", cookie=cookie)
                self.assertEqual(status, 200)
                self.assertEqual(json.loads(body), records[0])
                status, _, body = request(restarted, f"history/{result_id}/original", cookie=cookie)
                self.assertEqual(status, 200)
                self.assertEqual(Image.open(io.BytesIO(body)).size, (40, 30))
                status, _, body = request(restarted, "export", cookie=cookie)
                self.assertEqual(status, 200)
                with ZipFile(io.BytesIO(body)) as archive:
                    self.assertIn(b"sample", archive.read("history.json"))
                    self.assertIn(b"apple", archive.read("history.csv"))

    def test_history_schema_migrates_existing_results(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "old.sqlite3"
            with sqlite3.connect(database) as old:
                old.executescript(SCHEMA.replace("    detections TEXT NOT NULL DEFAULT '[]',\n", "")
                                      .replace("    nutrition TEXT NOT NULL DEFAULT 'null',\n", ""))
                old.execute("INSERT INTO accounts VALUES (1,'legacy',X'00',X'00',0,1)")
                old.execute("INSERT INTO results VALUES (? ,1,'photo','boxes','old.jpg','{}','{}','[]',1,?,NULL)",
                            ("b" * 32, image_bytes("JPEG")))
            migrated = FreshAccounts(database).list_results({"id": 1})[0]
            self.assertEqual(migrated["detections"], [])
            self.assertIsNone(migrated["nutrition"])

    def test_account_switch_saves_the_same_scene_with_a_long_title(self):
        with tempfile.TemporaryDirectory() as directory:
            photo = image_bytes("JPEG")
            record = {
                "id": "c" * 32, "title": "ф" * 200 + ".jpg", "kind": "photo", "mode": "boxes",
                "counts": {"pear": 1}, "targets": {}, "shown": ["pear"], "originalSize": len(photo),
            }
            payload = json.dumps(record).encode() + b"\n" + photo
            with account_server(Path(directory) / "fresh.sqlite3") as port:
                saved = []
                for user in ("firstuser", "seconduser"):
                    status, headers, _ = request(port, "register", method="POST", body=json.dumps({
                        "username": user, "password": "local-test-password",
                    }).encode())
                    self.assertEqual(status, 200)
                    cookie = headers["Set-Cookie"].split(";", 1)[0]
                    status, _, body = request(port, "history", method="POST", body=payload,
                                              cookie=cookie, mime="application/octet-stream")
                    self.assertEqual(status, 201)
                    result_id = json.loads(body)["id"]
                    self.assertEqual(request(port, f"history/{result_id}/original", cookie=cookie)[0], 200)
                    saved.append((cookie, result_id))
                (first, original_id), (second, second_id) = saved
                self.assertEqual(original_id, record["id"])
                self.assertNotEqual(second_id, original_id)
                self.assertEqual(request(port, f"history/{second_id}/original", cookie=first)[0], 404)
                self.assertEqual(request(port, f"history/{original_id}", method="DELETE", cookie=first)[0], 200)
                status, _, body = request(port, "history", method="POST", body=payload, cookie=second,
                                          mime="application/octet-stream")
                self.assertEqual((status, json.loads(body)["id"]), (201, second_id))
                status, _, history = request(port, "history", cookie=second)
                self.assertEqual(status, 200)
                self.assertEqual([(r["id"], r["title"]) for r in json.loads(history)["results"]], [(second_id, "ф" * 150)])

    def test_reencoding_keeps_noisy_jpeg_within_snapshot_limit(self):
        side = 960
        photo = Image.frombytes("RGB", (side, side), Random(42).randbytes(side * side * 3))
        source = io.BytesIO()
        photo.save(source, "JPEG", quality=64)
        self.assertLessEqual(source.tell(), MAX_IMAGE_BYTES)
        stored = clean_jpeg(source.getvalue())
        self.assertLessEqual(len(stored), MAX_IMAGE_BYTES)
        with Image.open(io.BytesIO(stored)) as image:
            self.assertEqual((image.format, image.size), ("JPEG", (side, side)))

    def test_autosaved_live_scene_keeps_first_nonempty_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            photo = image_bytes("JPEG")
            result = {
                "id": "d" * 32, "owner": "liveuser", "title": "", "kind": "live", "mode": "boxes",
                "targets": {}, "originalSize": len(photo),
            }
            with account_server(Path(directory) / "fresh.sqlite3") as port:
                status, headers, _ = request(port, "register", method="POST", body=json.dumps({
                    "username": "liveuser", "password": "local-test-password",
                }).encode())
                self.assertEqual(status, 200)
                cookie = headers["Set-Cookie"].split(";", 1)[0]
                for owner, counts, expected in (
                    ("otheruser", {}, 401), ("liveuser", {}, 201),
                    ("liveuser", {"pear": 1}, 201), ("liveuser", {}, 201), ("liveuser", {"apple": 3}, 201),
                ):
                    payload = json.dumps({**result, "owner": owner, "counts": counts, "shown": list(counts)}).encode()
                    status, _, _ = request(port, "history", method="POST", body=payload + b"\n" + photo,
                                           cookie=cookie, mime="application/octet-stream")
                    self.assertEqual(status, expected)
                status, _, body = request(port, "history", cookie=cookie)
                self.assertEqual(status, 200)
                self.assertEqual([row["counts"] for row in json.loads(body)["results"]], [{"pear": 1}])

    def test_clear_and_shared_delete_only_affect_the_owners_videos(self):
        with tempfile.TemporaryDirectory() as directory:
            photo = image_bytes("JPEG")
            with account_server(Path(directory) / "fresh.sqlite3") as port:
                cookies = {}
                for owner in ("privateuser", "shareduser"):
                    status, headers, _ = request(port, "register", method="POST", body=json.dumps({
                        "username": owner, "password": "local-test-password",
                    }).encode())
                    self.assertEqual(status, 200)
                    cookies[owner] = headers["Set-Cookie"].split(";", 1)[0]
                private, shared = cookies["privateuser"], cookies["shareduser"]
                for index, (cookie, kind) in enumerate(((private, "photo"), (private, "live"),
                                                       (private, "video"), (private, "video"), (shared, "video"),
                                                       (shared, "video"), (shared, "photo")), 1):
                    record = {"id": f"{index:032x}", "title": "sample", "kind": kind, "mode": "boxes",
                              "counts": {}, "targets": {}, "shown": [], "originalSize": len(photo)}
                    payload = json.dumps(record).encode() + b"\n" + photo
                    self.assertEqual(request(port, "history", method="POST", body=payload,
                                             cookie=cookie, mime="application/octet-stream")[0], 201)
                self.assertEqual(request(port, "sharing", method="POST", body=b'{"sharing":true}', cookie=shared)[0], 200)
                wrong = request(port, "history/videos", method="DELETE", body=b'{"owner":"shareduser"}', cookie=private)
                self.assertEqual(wrong[0], 401)
                cleared = request(port, "history/videos", method="DELETE", body=b'{"owner":"privateuser"}', cookie=private)
                self.assertEqual((cleared[0], json.loads(cleared[2])), (200, {"deleted": 2}))
                own = json.loads(request(port, "history", cookie=private)[2])["results"]
                public = json.loads(request(port, "shared")[2])["results"]
                self.assertCountEqual([row["kind"] for row in own], ["photo", "live"])
                self.assertCountEqual([row["id"] for row in public], [f"{n:032x}" for n in (5, 6, 7)])
                self.assertTrue(all("canDelete" not in row for row in public))
                owner_view = json.loads(request(port, "shared", cookie=shared)[2])["results"]
                self.assertCountEqual([r["id"] for r in owner_view if r.get("canDelete")], [f"{n:032x}" for n in (5, 6)])
                self.assertEqual(request(port, f"shared/{5:032x}", method="DELETE", cookie=private)[0], 404)
                self.assertEqual(request(port, f"shared/{7:032x}", method="DELETE", cookie=shared)[0], 404)
                self.assertEqual(request(port, f"shared/{5:032x}", method="DELETE", cookie=shared)[0], 200)
                cleared_shared = request(port, "history/videos", method="DELETE", body=b'{"owner":"shareduser"}', cookie=shared)
                self.assertEqual((cleared_shared[0], json.loads(cleared_shared[2])), (200, {"deleted": 1}))
                self.assertEqual([row["id"] for row in json.loads(request(port, "shared")[2])["results"]], [f"{7:032x}"])

    def test_yolo_box_and_mask_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.txt"
            path.write_text("0 .5 .5 .5 .5\n1 0 0 .5 0 .5 .5\n", encoding="utf-8")
            boxes = label_boxes(path, 100, 100, {0: "banana", 1: "apple"}, {"apple": 1, "banana": 2})
            self.assertEqual(boxes, [(2, [25, 25, 50, 50]), (1, [0, 0, 50, 50])])

    def test_metrics_include_false_positives_on_negative_photos(self):
        box = [0, 0, 10, 10]
        dataset = {
            "images": [{"id": 1, "file_name": "apple.jpg"}, {"id": 2, "file_name": "empty.jpg"}],
            "categories": [{"id": 1, "name": "apple"}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "iscrowd": 0, "area": 100, "bbox": box}],
        }
        predictions = [
            {"image_id": 1, "category_id": 1, "bbox": box, "score": 0.9},
            {"image_id": 2, "category_id": 1, "bbox": box, "score": 0.8},
        ]
        report = summarize(dataset, predictions, predictions, 0.50)
        self.assertAlmostEqual(report["mAP50"], 1)
        self.assertAlmostEqual(report["count_mae"], 0.5)
        self.assertEqual(report["negative_photos"], 1)
        self.assertAlmostEqual(report["per_class"]["apple"]["precision"], 0.5)
        self.assertAlmostEqual(report["macro_f1"], 2 / 3)


if __name__ == "__main__":
    unittest.main()
