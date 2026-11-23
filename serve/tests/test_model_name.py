"""A request names the model it wants. With one model served, a request naming none, a null one, an empty or an unknown
name is answered by that one model, as llama.cpp does, and the reply names the served model. With several models a name
that serves nothing, or no name at all, is a 404 in the API's own shape (mock engines)."""
from __future__ import annotations

import http.client
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.router import Router  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ALIAS, FILE = "Qwen 3.8 FN", "Qwen3.8-FN-NVFP4.basalt"
ALIAS2, FILE2 = "Other 1", "Other1.basalt"
MSGS = [{"role": "user", "content": "hi"}]
PATHS = {"/v1/chat/completions": {"messages": MSGS, "max_tokens": 8},
         "/v1/messages": {"messages": MSGS, "max_tokens": 8},
         "/v1/messages/count_tokens": {"messages": MSGS},
         "/v1/responses": {"input": "hi", "max_output_tokens": 8}}


class Base(unittest.TestCase):
    """One server per subclass: the models it serves are `MODELS`, one entry per model file."""
    MODELS = ((ALIAS, FILE),)

    def setUp(self):
        tok = ByteTokenizer()
        svcs = []
        for alias, file in self.MODELS:
            engine = MockEngine(tok, ["Hello."], max_context=4096)
            engine.model_path = "/packs/" + file
            svcs.append(Service(engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"), model_name=alias))
        self.httpd = serve(svcs[0] if len(svcs) == 1 else Router(svcs), port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, path, body):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            c.request("POST", path, body=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
            r = c.getresponse()
            return r.status, r.read().decode()
        finally:
            c.close()

    def assert_name_404(self, path, name):
        """A name of its own that serves nothing: the 404 in the shape of the API called."""
        status, raw = self.post(path, {"model": name, **PATHS[path]})
        self.assertEqual(status, 404, raw)
        want = f"model: {name}" if path.startswith("/v1/messages") else f"The model '{name}' does not exist"
        err = json.loads(raw)
        if path.startswith("/v1/messages"):
            self.assertEqual(err, {"type": "error", "error": {"type": "not_found_error", "message": want}})
        else:
            self.assertEqual(err, {"error": {"message": want, "type": "invalid_request_error",
                                             "param": "model", "code": "model_not_found"}})

    def assert_no_name_404(self, path, body):
        """No name of any kind: the request says which model it wants, and here it does not."""
        status, raw = self.post(path, {**body, **PATHS[path]})
        self.assertEqual(status, 404, raw)
        err = json.loads(raw)
        if path.startswith("/v1/messages"):
            self.assertEqual(err["error"], {"type": "not_found_error", "message": "model: required"})
        else:
            self.assertEqual(err["error"]["message"], "model is required")
            self.assertEqual(err["error"]["param"], "model")


class ModelName(Base):
    def test_the_listed_name_and_the_file_name_are_served(self):
        for path, body in PATHS.items():
            for name in (ALIAS, FILE):
                with self.subTest(path=path, name=name):
                    status, _ = self.post(path, {"model": name, **body})
                    self.assertEqual(status, 200)

    def test_an_unknown_name_is_answered_by_the_only_model(self):
        # one model served: an unknown name is answered by it, naming the served model, never the requested one
        for path, body in PATHS.items():
            with self.subTest(path=path):
                status, raw = self.post(path, {"model": "gpt-x", **body})
                self.assertEqual(status, 200, raw)
                if path != "/v1/messages/count_tokens":     # that one returns only a token count
                    self.assertIn(f'"model": "{ALIAS}"', raw)
                    self.assertNotIn("gpt-x", raw)

    def test_an_empty_name_is_answered_by_the_only_model(self):
        # one model served: an empty name serves nothing of its own, so it too is answered by the only model
        for path, body in PATHS.items():
            with self.subTest(path=path):
                status, raw = self.post(path, {"model": "", **body})
                self.assertEqual(status, 200, raw)
                if path != "/v1/messages/count_tokens":     # that one returns only a token count
                    self.assertIn(f'"model": "{ALIAS}"', raw)

    def test_no_name_or_a_null_one_goes_to_the_only_model(self):
        for path, body in PATHS.items():
            for extra in ({}, {"model": None}):
                with self.subTest(path=path, extra=extra):
                    status, raw = self.post(path, {**extra, **body})
                    self.assertEqual(status, 200, raw)
                    if path != "/v1/messages/count_tokens":     # it answers a count, not a message
                        self.assertIn(f'"model": "{ALIAS}"', raw)

    def test_two_models_keep_the_404(self):
        tok = ByteTokenizer()
        first, second = MockEngine(tok, ["Hello."], max_context=4096), MockEngine(tok, ["Hi."], max_context=4096)
        first.model_path, second.model_path = "/packs/" + FILE, "/packs/" + FILE2
        tmpl = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")
        router = Router([Service(first, tok, tmpl, model_name=ALIAS),
                         Service(second, tok, tmpl, model_name=ALIAS2)])
        httpd = serve(router, port=0)
        port = httpd.server_address[1]
        try:
            def post(body):
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
                try:
                    c.request("POST", "/v1/chat/completions", body=json.dumps(body).encode(),
                              headers={"Content-Type": "application/json"})
                    r = c.getresponse()
                    return r.status, r.read().decode()
                finally:
                    c.close()
            base = {"messages": MSGS, "max_tokens": 8}
            for extra, want in (({"model": "gpt-x"}, "The model 'gpt-x' does not exist"), ({}, "model is required")):
                with self.subTest(extra=extra):
                    status, raw = post({**base, **extra})
                    self.assertEqual(status, 404)
                    err = json.loads(raw)["error"]
                    self.assertEqual(err["message"], want)
                    self.assertEqual(err["param"], "model")
            self.assertEqual(post({**base, "model": ALIAS2})[0], 200)   # a served name is still answered
        finally:
            httpd.shutdown()
            httpd.server_close()
            router.stop()

    def test_the_response_names_the_served_model(self):
        for stream in (False, True):
            _, raw = self.post("/v1/chat/completions", {"model": FILE, "stream": stream, **PATHS["/v1/chat/completions"]})
            self.assertIn(f'"model": "{ALIAS}"', raw)
            self.assertNotIn(FILE, raw)
            _, raw = self.post("/v1/messages", {"model": FILE, "stream": stream, **PATHS["/v1/messages"]})
            self.assertIn(f'"model": "{ALIAS}"', raw)
            self.assertNotIn(FILE, raw)
            _, raw = self.post("/v1/responses", {"model": FILE, "stream": stream, **PATHS["/v1/responses"]})
            self.assertIn(f'"model": "{ALIAS}"', raw)
            self.assertNotIn(FILE, raw)


class SeveralModels(Base):
    MODELS = (("First", "first.basalt"), ("Second", "second.basalt"))

    def test_every_name_still_routes(self):
        for path, body in PATHS.items():
            for name in ("First", "second.basalt"):
                with self.subTest(path=path, name=name):
                    status, raw = self.post(path, {"model": name, **body})
                    self.assertEqual(status, 200, raw)

    def test_missing_or_null_is_404(self):
        for path in PATHS:
            for body in ({}, {"model": None}):
                with self.subTest(path=path, body=body):
                    self.assert_no_name_404(path, body)

    def test_an_empty_name_is_not_a_name(self):
        for path in PATHS:
            with self.subTest(path=path):
                self.assert_name_404(path, "")


if __name__ == "__main__":
    unittest.main()
