"""Serve the Fresh UI and accounts beside the existing fruit detector."""

import argparse
import json
import os
import re
import ssl
from functools import partial
from http.client import HTTPConnection, HTTPException
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.parse import urlsplit

from fresh_accounts import AccountError, FreshAccounts, handle_account_api, json_bytes


FRONTEND = Path(__file__).resolve().with_name("fresh")
PREDICT = "/detect/predict?model=medium-new"
DETECTION_ROUTES = {PREDICT: 12 * 1024 * 1024, f"{PREDICT}&format=geometry": 12 * 1024 * 1024, "/detect/frame": 2 * 1024 * 1024}


class FreshPreview(SimpleHTTPRequestHandler):
    def public_https(self):
        if self.server.public_https:
            return self.server.public_https
        if self.server.public_https_file:
            try:
                return self.server.public_https_file.read_text().strip()
            except OSError:
                pass
        return ""

    def secure_origin(self):
        host = self.headers.get("Host", "").lower()
        if not re.fullmatch(r"(?:[a-z0-9.-]+|\[::1\])(?::[0-9]{1,5})?", host):
            return None
        if isinstance(self.connection, ssl.SSLSocket):
            return f"https://{host}"
        # The VPS terminates TLS and forwards this exact authority through the Fresh tunnel.
        if (self.server.public_https and urlsplit(self.server.public_https).netloc == host
                and self.headers.get("X-Forwarded-Proto") == "https"
                and self.server.server_address[0] == "127.0.0.1" and self.client_address[0] == "127.0.0.1"):
            return self.server.public_https
        if self.server.server_address[0] == "127.0.0.1" and re.fullmatch(r"(?:localhost|127\.0\.0\.1)(?::[0-9]{1,5})?", host):
            return f"http://{host}"
        return None

    def account_client(self):
        return self.client_address[0]

    def log_request(self, code="-", size="-"):
        if not self.path.startswith("/api/fresh/") and (self.path != "/detect/frame" or str(code) not in ("200", "429")):
            super().log_request(code, size)

    def send_data(self, status, data, content_type, filename=None, cookie=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        if cookie:
            self.send_header("Set-Cookie", cookie)
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def json_response(self, status, body, cookie=None):
        return self.send_data(status, json_bytes(body), "application/json; charset=utf-8", cookie=cookie)

    def read_body(self, limit):
        try:
            length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            raise AccountError(400, "invalidRequest") from None
        if not 0 < length <= limit:
            raise AccountError(413, "requestTooLarge")
        try:
            self.connection.settimeout(30)
            payload = self.rfile.read(length)
        except OSError:
            raise AccountError(400, "invalidRequest") from None
        if len(payload) != length:
            raise AccountError(400, "invalidRequest")
        return payload

    def json_body(self):
        if self.headers.get_content_type() != "application/json":
            raise AccountError(415, "invalidRequest")
        try:
            payload = json.loads(self.read_body(8192))
        except (ValueError, RecursionError):
            raise AccountError(400, "invalidRequest") from None
        if not isinstance(payload, dict):
            raise AccountError(400, "invalidRequest")
        return payload

    def do_GET(self):
        path = urlsplit(self.path).path
        if path.startswith("/api/fresh/"):
            return handle_account_api(self, path)
        return super().do_GET()

    def do_HEAD(self):
        path = urlsplit(self.path).path
        if path.startswith("/api/fresh/"):
            self.send_error(405)
            return
        return super().do_HEAD()

    def do_DELETE(self):
        path = urlsplit(self.path).path
        if path.startswith("/api/fresh/"):
            return handle_account_api(self, path)
        self.send_error(404)

    def do_POST(self):
        path = urlsplit(self.path).path
        if path.startswith("/api/fresh/"):
            return handle_account_api(self, path)
        limit = DETECTION_ROUTES.get(self.path)
        if not limit:
            self.send_error(404)
            return
        connection = HTTPConnection("127.0.0.1", self.server.detector_port, timeout=60)
        try:
            payload = self.read_body(limit)
            connection.request("POST", self.path, body=payload, headers={"Content-Type": self.headers.get("Content-Type", "application/octet-stream")})
            response = connection.getresponse()
            self.send_data(response.status, response.read(), response.getheader("Content-Type", "application/json"))
        except AccountError as error:
            self.close_connection = True
            self.json_response(error.status, {"error": error.code})
        except (OSError, HTTPException):
            self.send_error(502)
        finally:
            connection.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", action="append", default=[])
    parser.add_argument("--port", type=int, default=2036)
    parser.add_argument("--detector-port", type=int, default=8766)
    data_directory = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    parser.add_argument("--database", type=Path, default=data_directory / "fresh" / "accounts.sqlite3")
    parser.add_argument("--cert", type=Path)
    parser.add_argument("--key", type=Path)
    parser.add_argument("--public-https-file", type=Path)
    parser.add_argument("--public-https", default="")
    args = parser.parse_args()
    if args.public_https:
        public = urlsplit(args.public_https)
        if public.scheme != "https" or not public.netloc or public.username or public.password or public.path not in ("", "/") or public.query or public.fragment:
            parser.error("--public-https must be an HTTPS origin")
    bindings = args.bind or ["127.0.0.1"]
    if bool(args.cert) != bool(args.key):
        parser.error("Supply both --cert and --key")
    tls = None
    if args.cert:
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.minimum_version = ssl.TLSVersion.TLSv1_2
        tls.load_cert_chain(args.cert, args.key)

    accounts = FreshAccounts(args.database.expanduser())
    handler = partial(FreshPreview, directory=str(FRONTEND))
    servers = []
    for address in bindings:
        server = ThreadingHTTPServer((address, args.port), handler)
        server.accounts = accounts
        server.detector_port = args.detector_port
        server.public_https_file = args.public_https_file
        server.public_https = args.public_https.rstrip("/")
        if tls:
            server.socket = tls.wrap_socket(server.socket, server_side=True)
        servers.append(server)
        print(f"Fresh on {'https' if tls else 'http'}://{address}:{server.server_port}/", flush=True)
    try:
        for server in servers[1:]:
            Thread(target=server.serve_forever, daemon=True).start()
        servers[0].serve_forever()
    finally:
        for server in servers:
            server.server_close()


if __name__ == "__main__":
    main()
