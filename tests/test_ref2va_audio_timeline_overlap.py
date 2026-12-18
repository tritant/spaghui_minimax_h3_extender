"""Issue #120: nominal Ref2VA Motion Context overlap and audio references.

Run without ComfyUI, torch or a GPU. The actual planning, selection and cropping
helpers are extracted from extender.py and use the real native Full Batch
planning decorator; waveform tensor storage, the Audio VAE encoder and the
active batch state are replaced by test doubles.
"""
import ast
from collections.abc import Mapping
import logging
from pathlib import Path
import re
import runpy
import threading
import types
import unittest
from unittest.mock import Mock


ROOT = Path(__file__).resolve().parents[1]
FUNCTIONS = {
    "_align_frame_count",
    "_duration_to_frames",
    "_audio_duration_seconds",
    "_slice_ref_audio",
    "_select_standalone_audio_refs_for_prompt",
    "_build_standalone_audio_clip_plan",
    "_prepare_standalone_audio_refs",
}
CONSTANTS = {
    "FPS",
    "MAX_STANDALONE_AUDIO_REFS",
    "MIN_REF_AUDIO_SECONDS",
    "MAX_REF_AUDIO_SECONDS",
    "REF_AUDIO_TIMELINE_SPLIT_SECONDS",
    "_AUDIO_TAG_RE",
}


class Waveform:
    """Track sample indices through the actual cropping helper."""

    def __init__(self, length, start=0):
        self.shape = (1, 1, length)
        self.ndim = 3
        self.start = start

    def __getitem__(self, key):
        assert key[0] is Ellipsis
        window = key[1]
        assert isinstance(window, slice)
        start, stop, step = window.indices(self.shape[-1])
        assert step == 1
        return Waveform(max(0, stop - start), self.start + start)


def audio(seconds, sr=24000):
    return {"waveform": Waveform(round(seconds * sr)), "sample_rate": sr}


def cards(*seconds, prompts=None):
    prompts = prompts or ["<Audio 1>"] * len(seconds)
    return [{"duration": d, "prompt": p} for d, p in zip(seconds, prompts)]


class AudioTimelineOverlapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tree = ast.parse((ROOT / "extender.py").read_text(encoding="utf-8"))
        cls.tree = tree
        nodes = [
            node
            for node in tree.body
            if (isinstance(node, ast.FunctionDef) and node.name in FUNCTIONS)
            or (
                isinstance(node, ast.Assign)
                and any(
                    isinstance(target, ast.Name) and target.id in CONSTANTS
                    for target in node.targets
                )
            )
        ]
        cls.batch = types.SimpleNamespace(**runpy.run_path(str(ROOT / "native" / "batch.py")))
        cls.ns = {
            "_batch": cls.batch,
            "Mapping": Mapping,
            "re": re,
            "torch": types.SimpleNamespace(is_tensor=lambda x: isinstance(x, Waveform)),
            "_LOG": logging.getLogger("test_ref2va_audio_timeline"),
            # Preserve the selected waveform so start and length can be asserted.
            "_encode_ref_audio": lambda _vae, a: (a["waveform"], 1),
        }
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "audio_helpers", "exec"), cls.ns)
        cls.plan = staticmethod(cls.ns["_build_standalone_audio_clip_plan"])
        cls.prepare = staticmethod(cls.ns["_prepare_standalone_audio_refs"])
        cls.fps = cls.ns["FPS"]

    def frame_offsets(self, plan, slot=1):
        return [round(offsets[slot] * self.fps) for _, _, offsets in plan]

    def prepared(self, entry, duration, **kwargs):
        selected, _, offsets = entry
        return self.prepare(object(), selected, offsets, duration, **kwargs)

    def test_all_context_lengths(self):
        for overlap in (0, 5, 22, 39, 56):
            with self.subTest(overlap=overlap):
                plan = self.plan(cards(5, 5, 5), [audio(30)], overlap_frames=overlap)
                self.assertEqual(self.frame_offsets(plan), [0, 124-overlap, 2*(124-overlap)])

    def test_motion_context_off_default(self):
        plan = self.plan(cards(5, 5, 5), [audio(30)])
        self.assertEqual(self.frame_offsets(plan), [0, 124, 248])

    def test_reported_variable_durations(self):
        plan = self.plan(cards(5, 8.5, 10), [audio(30)], overlap_frames=39)
        self.assertEqual(self.frame_offsets(plan), [0, 85, 255])
        expected = [(0, 124), (85, 209), (255, 243)]
        for entry, (start, length) in zip(plan, expected):
            _, blocks, slots = self.prepared(entry, length/self.fps, cache={})
            self.assertEqual(slots, [1])
            wave = blocks[0]["audio_latent"]
            self.assertEqual(wave.start, start*1000)
            self.assertEqual(wave.shape[-1], length*1000)

    def test_actual_second_window_sample_range_at_48khz(self):
        plan = self.plan(cards(5, 5), [audio(30, sr=48000)], overlap_frames=39)
        _, blocks, slots = self.prepared(plan[1], 124/self.fps, cache={})
        self.assertEqual(slots, [1])
        wave = blocks[0]["audio_latent"]
        self.assertEqual(wave.start, 85*2000)
        self.assertEqual(wave.shape[-1], 124*2000)

    def test_short_global_voice_is_reusable_and_cached(self):
        plan = self.plan(cards(5, 5, 5), [audio(3)], overlap_frames=39)
        cache = {}
        for entry in plan:
            _, blocks, slots = self.prepared(entry, 124/self.fps, cache=cache)
            self.assertEqual(slots, [1])
            wave = blocks[0]["audio_latent"]
            self.assertEqual((wave.start, wave.shape[-1]), (0, 72000))
        self.assertEqual(len(cache), 1)

    def test_short_global_voice_motion_off(self):
        plan = self.plan(cards(5, 5), [audio(3)])
        for entry in plan:
            _, blocks, slots = self.prepared(entry, 124/self.fps, cache={})
            self.assertEqual(slots, [1])
            self.assertEqual(blocks[0]["audio_latent"].start, 0)

    def test_local_audio_overrides_offset_and_keeps_full_reference(self):
        for length, expected in ((12, 12), (20, 15)):
            with self.subTest(length=length):
                _, blocks, slots = self.prepare(
                    object(), [audio(length)], {1: 85/self.fps}, 124/self.fps,
                    full_audio_slots={1}, cache={}, log_timeline=True,
                )
                self.assertEqual(slots, [1])
                wave = blocks[0]["audio_latent"]
                self.assertEqual((wave.start, wave.shape[-1]), (0, expected*24000))

    def test_timeline_tail_and_exhaustion(self):
        plan = self.plan(cards(5, 5, 5, 5), [audio(10)], overlap_frames=39)
        _, blocks, slots = self.prepared(plan[2], 124/self.fps, cache={})
        self.assertEqual(slots, [1])
        wave = blocks[0]["audio_latent"]
        self.assertEqual((wave.start, wave.shape[-1]), (170000, 70000))
        self.assertEqual(self.prepared(plan[3], 124/self.fps), ([], [], []))

    def test_independent_slot_cursors(self):
        plan = self.plan(
            cards(5, 5, 5, 5, prompts=["<Audio 1>", "<Audio 2>", "<Audio 1>", "<Audio 2>"]),
            [audio(30), audio(30)], overlap_frames=39,
        )
        self.assertEqual(
            [offsets for _, _, offsets in plan],
            [{1: 0.0}, {2: 0.0}, {1: 85/self.fps}, {2: 85/self.fps}],
        )

    def test_multiple_refs_cumulative_limit_unchanged(self):
        inputs = [audio(30), audio(30), audio(30)]
        plan = self.plan(cards(5, prompts=["<Audio 1> <Audio 2> <Audio 3>"]), inputs, overlap_frames=39)
        with self.assertRaisesRegex(ValueError, "cumulative audio-reference limit"):
            self.prepared(plan[0], 124/self.fps)

    def test_validated_and_computed_cards_keep_timeline_positions(self):
        configs = cards(5, 5, 5)
        configs[0]["validated"] = True
        configs[1]["computed"] = True
        plan = self.plan(configs, [audio(30)], overlap_frames=39)
        self.assertEqual(self.frame_offsets(plan), [0, 85, 170])

    def test_no_audio(self):
        plan = self.plan(cards(5, 5), [], overlap_frames=39)
        self.assertEqual([offsets for _, _, offsets in plan], [{}, {}])
        self.assertEqual(self.prepared(plan[0], 124/self.fps), ([], [], []))

    def test_timeline_log_matches_actual_window(self):
        plan = self.plan(cards(5, 5), [audio(30)], overlap_frames=39)
        with self.assertLogs("test_ref2va_audio_timeline", level="INFO") as logs:
            self.prepared(plan[1], 124/self.fps, log_timeline=True)
        self.assertIn("ref_audio_1 source 3.542–8.708s", logs.output[0])

    def _active_batch(self, clean_start=True):
        return types.SimpleNamespace(
            owner=threading.get_ident(), disabled=False, clean_start=clean_start,
            prompts=[], stop=Mock(),
        )

    def test_native_full_batch_decorator_forwards_overlap_with_audio(self):
        batch = self._active_batch()
        token = self.batch.ACTIVE.set(batch)
        try:
            plan = self.plan(cards(5, 5, 5), [audio(30)], overlap_frames=39)
        finally:
            self.batch.ACTIVE.reset(token)
        self.assertEqual(self.frame_offsets(plan), [0, 85, 170])
        batch.stop.assert_called_once()
        self.assertEqual(batch.prompts, [])

    def test_native_full_batch_shared_images_path_unchanged(self):
        batch = self._active_batch()
        cfg = cards(5, 8.5, 10, prompts=["one", "two", "three"])
        token = self.batch.ACTIVE.set(batch)
        try:
            plan = self.plan(cfg, [None, None, None], overlap_frames=39)
        finally:
            self.batch.ACTIVE.reset(token)
        self.assertEqual([offsets for _, _, offsets in plan], [{}, {}, {}])
        self.assertEqual(batch.prompts, ["one", "two", "three"])
        batch.stop.assert_not_called()

    def test_native_full_batch_resume_fallback_unchanged(self):
        batch = self._active_batch(clean_start=False)
        token = self.batch.ACTIVE.set(batch)
        try:
            plan = self.plan(cards(5, 5), [None, None, None], overlap_frames=39)
        finally:
            self.batch.ACTIVE.reset(token)
        self.assertEqual([offsets for _, _, offsets in plan], [{}, {}])
        batch.stop.assert_called_once()
        self.assertEqual(batch.prompts, [])

    def test_motion_context_path_passes_overlap(self):
        calls = [
            n for n in ast.walk(self.tree)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "_build_standalone_audio_clip_plan"
        ]
        self.assertEqual(len(calls), 1)
        kw = {n.arg: n.value for n in calls[0].keywords}
        self.assertEqual(ast.unparse(kw["overlap_frames"]), "int(context_length)")


if __name__ == "__main__":
    unittest.main()
