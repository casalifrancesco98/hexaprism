"""Regression checks for the public English release."""

import importlib.resources
import unittest
from unittest.mock import patch

from hexaprism import Session, __version__
from hexaprism.chat import LocalChat
from hexaprism.cli import parser
from hexaprism.gguf import messages


class ReleaseTests(unittest.TestCase):
    def test_packaged_ui(self):
        page = (
            importlib.resources.files("hexaprism").joinpath("lab.html").read_text(encoding="utf-8")
        )
        self.assertIn('lang="en"', page)
        self.assertIn("Test your model", page)
        self.assertEqual(__version__, "1.0.0")

    def test_language_default(self):
        args = parser().parse_args(["lab", "--model", "fixture"])
        self.assertEqual(args.language, "en")
        self.assertIn("A, B, C or D.", messages("q", list("1234"))[0])
        with self.assertRaises(ValueError):
            Session("fixture", language="unknown")

    def test_archived_prompt(self):
        system, user = messages("q", list("1234"), language="it")
        self.assertEqual(
            system, "Rispondi solo con la lettera della risposta corretta: A, B, C o D."
        )
        self.assertEqual(user, "q\nA. 1\nB. 2\nC. 3\nD. 4")

    def test_profile_language_isolation(self):
        en, it = Session("fixture"), Session("fixture", language="it")
        identity = it.signature("bounded", 4)
        self.assertNotEqual(en.signature("bounded", 4), identity)
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            en.ask("q", list("1234"), profile=type("Profile", (), {"identity": identity})())

    def test_chat_prompt_selection(self):
        for language in ("en", "it"):
            with patch.object(LocalChat, "__call__", return_value="A") as request:
                Session("fixture", language=language).chat.vote("q", list("12"))
                self.assertEqual(request.call_args.args, messages("q", list("12"), language))
