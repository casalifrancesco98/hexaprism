"""Minimal same-origin UI for one explicit, local session."""

import json
import secrets
import threading
import webbrowser
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, status, result, mime="application/json"):
        data = (
            json.dumps(result, allow_nan=False) if mime == "application/json" else result
        ).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'",
        )
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.headers.get("Host") != self.server.origin[7:] or self.path != "/":
            return self.send(404, {})
        template = files("hexaprism").joinpath("lab.html").read_text(encoding="utf-8")
        return self.send(200, template.replace("__SESSION__", self.server.token), "text/html")

    def do_POST(self):
        s = self.server
        if (
            self.path != "/run"
            or self.headers.get("Host") != s.origin[7:]
            or self.headers.get("Origin") != s.origin
            or self.headers.get("X-Hexaprism") != s.token
        ):
            return self.send(403, {})
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n <= 32768:
                return self.send(413, {"error": "Input too long"})
            data = json.loads(self.rfile.read(n))
            with s.lock:
                if data["task"] == "choice":
                    obj = s.session.ask(
                        data["question"], data["options"], data["strategy"], s.profile
                    )
                elif data["task"] == "field":
                    obj = asdict(
                        s.session.extract(data["document"], data["anchor"], policy=data["policy"])
                    )
                else:
                    raise ValueError("Unknown task")
            self.send(200, obj)
        except (ValueError, TypeError, KeyError, AttributeError, RuntimeError) as err:
            self.send(400, {"error": str(err)[:300]})


def server(session, profile=None):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    srv.origin = f"http://127.0.0.1:{srv.server_port}"
    srv.token = secrets.token_urlsafe(24)
    srv.lock = threading.Lock()
    srv.session = session
    srv.profile = profile
    return srv


def serve(session, profile=None, launch=True):
    with server(session, profile) as srv:
        print(srv.origin + "/", flush=True)
        if launch:
            threading.Timer(0.5, webbrowser.open, args=[srv.origin + "/"]).start()
        try:
            srv.serve_forever()
        finally:
            with srv.lock:
                pass
