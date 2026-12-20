import http.client
import json
import tempfile
import threading
import unittest
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from hexaprism import BackendError, Calibration, LocalChat, Session, checked, strict_object, study
from hexaprism.chat import Incomplete, parse_vote
from hexaprism.lab import server


@contextmanager
def running(srv):
    thread = threading.Thread(target=lambda: srv.serve_forever(poll_interval=0.025), daemon=True)
    thread.start()
    try:
        yield srv
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2)


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.captured = (self.path, data)
        if self.path == "/api/chat":
            out = {"done": True, "message": {"content": "A"}, "done_reason": "stop"}
        else:
            out = {"choices": [{"message": {"content": "B"}, "finish_reason": "stop"}]}
        if data["model"] == "truncated":
            out["done_reason"] = "length"
        self.send_response(302 if data["model"] == "redirect" else 200)
        self.end_headers()
        self.wfile.write(json.dumps(out).encode())


class LocalTests(unittest.TestCase):
    def test_bad_origin(self):
        for url in [
            "https://localhost:8000",
            "http://example.org:1",
            "http://localhost:123/v1",
            "http://127.0.0.1:8000@elsewhere:11",
            "http://foo@localhost:80",
            "http://127.0.0.1:80/test",
            "http://localhost:200/?k=1",
        ]:
            with self.assertRaises(ValueError):
                LocalChat("m", origin=url)

    def test_alternate(self):
        self.assertEqual(parse_vote("B. Rome", ("x", "Rome")), "B")
        self.assertEqual(parse_vote("a)", ("one", "two")), "A")
        for a in ["", "B. X", "A. Rome", "B or A", "A: A", "C", "the answer is A"]:
            with self.assertRaises(BackendError):
                parse_vote(a, ("x", "Rome"))

    def test_api(self):
        with running(ThreadingHTTPServer(("127.0.0.1", 0), Fake)) as srv:
            origin = "http://127.0.0.1:" + str(srv.server_port)
            for backend, label, path in [
                ("ollama", "A", "/api/chat"),
                ("openai", "B", "/v1/chat/completions"),
            ]:
                c = LocalChat("model", backend, origin)
                self.assertEqual(c.vote("q", ["x", "y"]), label)
                self.assertEqual(srv.captured[0], path)
                self.assertFalse(srv.captured[1]["stream"])
                self.assertEqual(c("s", "p", json_mode=True), label)
                self.assertIn(
                    "response_format" if backend == "openai" else "format", srv.captured[1]
                )
            with self.assertRaises(BackendError):
                LocalChat("redirect", origin=origin)("s", "q")
            cut = LocalChat("truncated", origin=origin)
            with self.assertRaises(Incomplete):
                cut("s", "q")
            c = checked(cut, "s", "p", strict_object)
            self.assertFalse(c.accepted)
            self.assertEqual(c.attempts, 2)

    def test_calibrate_evaluate(self):
        with tempfile.TemporaryDirectory() as td, Session("mock") as session:
            session.scorer = lambda q, v: "AB"[v.index("Rome")]
            file = Path(td) / "data.jsonl"
            prof = Path(td) / "profile.json"

            def write(prefix):
                file.write_text(
                    "".join(
                        json.dumps(dict(question=prefix + str(i), options=["Rome", "Asti"], gold=g))
                        + "\n"
                        for i, g in enumerate("AAAB")
                    )
                )

            write("cal")
            score = study(session, file, "single", save_profile=prof)
            self.assertEqual(score["hits"], 3)
            profile = Calibration.load(prof)
            with self.assertRaises(ValueError):
                study(session, file, "single", profile)
            write("other")
            out = study(session, file, "single", profile)
            self.assertLess(out["calibrated_brier"], 0.25)
            with self.assertRaises(ValueError):
                study(session, file, "adaptive", profile)

    def test_lab(self):
        with Session("mock") as session:
            session.scorer = lambda q, v: "ABCD"[v.index("Rome")]
            with running(server(session)) as srv:

                def request(method, path, headers=None, data=None):
                    c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=4)
                    try:
                        c.request(
                            method,
                            path,
                            body=json.dumps(data).encode() if data else None,
                            headers=headers or {},
                        )
                        resp = c.getresponse()
                        return resp.status, resp.read()
                    finally:
                        c.close()

                code, body = request("GET", "/")
                self.assertEqual(code, 200)
                self.assertIn(srv.token.encode(), body)
                self.assertEqual(request("POST", "/run")[0], 403)
                headers = {"X-Hexaprism": srv.token, "Origin": srv.origin}
                code, resp = request(
                    "POST",
                    "/run",
                    headers,
                    {
                        "task": "choice",
                        "question": "q",
                        "options": ["Paris", "Rome", "Oslo", "Kobe"],
                        "strategy": "bounded",
                    },
                )
                self.assertEqual(code, 200)
                self.assertEqual(json.loads(resp)["calls"], 3)
                code, resp = request(
                    "POST",
                    "/run",
                    headers,
                    {
                        "task": "field",
                        "document": "A | current RR-4402",
                        "anchor": "A",
                        "policy": "rules",
                    },
                )
                self.assertEqual(json.loads(resp)["value"]["value"], "RR-4402")
                self.assertEqual(request("POST", "/run", headers, {"task": "invalid"})[0], 400)
                self.assertEqual(request("GET", "/", {"Host": "foreign"})[0], 404)
