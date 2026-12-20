"""Regression for Ref2VA without reference media. Run on CPU from the pack."""
from contextlib import contextmanager
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]


class TextOnlyEncoderTests(unittest.TestCase):
    def test_selects_encoder_and_uses_runtime_check(self):
        component = SimpleNamespace(vram_gib=7)
        checkpoint, checked = Mock(), Mock()
        embeddings = SimpleNamespace(ndim=3)

        @contextmanager
        def operation(selected, callback):
            self.assertIs(selected, component)
            self.assertIs(callback, checkpoint)
            runtime.models = selected
            try:
                yield checked
            finally:
                runtime.models = None

        def encode(rt, model, prompt, check):
            self.assertIs(rt.models, component)
            self.assertIs(model, component)
            self.assertEqual(prompt, "A quiet street.")
            self.assertIs(check, checked)
            return embeddings

        runtime = SimpleNamespace(operation=operation)
        modules = {
            "torch": sys.modules.get("torch", SimpleNamespace()),
            "native.services": SimpleNamespace(runtime=lambda: runtime, checkpoint=lambda: checkpoint),
            "diffusion.minimax_h3.backend": SimpleNamespace(backend=SimpleNamespace(encode=encode)),
        }
        with patch.object(sys, "path", [str(ROOT), *sys.path]), patch.dict(sys.modules, modules):
            models = runpy.run_path(str(ROOT / "native" / "models.py"), run_name="native.models")
            encoder = models["H3TextEncoder"](component)
            for previous in (None, SimpleNamespace(vram_gib=2)):
                with self.subTest(previous=previous):
                    runtime.models = previous
                    tokens = encoder.tokenize("A quiet street.", minimax_ref_items=[])
                    (output, metadata), = encoder.encode_from_tokens_scheduled(tokens)
                    self.assertIs(output, embeddings)
                    self.assertIsNone(metadata["minimax_text_tags"])
                    self.assertIsNone(runtime.models)


if __name__ == "__main__":
    unittest.main()
