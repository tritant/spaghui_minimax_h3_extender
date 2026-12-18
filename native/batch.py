"""Scoped fast path for fresh Ref2VA batches sharing the same still images.

Only embeddings and an optional read-only DiT reader cross a clip boundary.
Never retain a GPU model. Resume, validation and Refine use the ordinary path.
"""

from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
import os
import threading

TAG = "H3 batch"
MIB = 1 << 20
GIB = 1 << 30
MAX_EXTRA = 32 << 20
SMALL_EXTRA = 16 << 20
ACTIVE = ContextVar("h3_image_batch", default=None)


def stamp(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_mtime_ns, s.st_ctime_ns, s.st_size


def headroom(limit):
    import psutil

    try:
        available = psutil.virtual_memory().available
        if limit:
            available = min(available, limit - psutil.Process().memory_info().rss)
        return available
    except psutil.Error:
        return 0


class Batch:
    def __init__(self, kw, log):
        import psutil

        self.log = log
        self.owner = threading.get_ident()
        self.stamps = {}
        self.paths = {}
        limits = []
        for name in ("model", "clip", "vae", "audio_vae"):
            c = getattr(kw.get(name), "component", None)
            cap = getattr(c, "ram_gib", 0)
            if cap:
                limits.append(int(cap * GIB))
            if name not in ("model", "clip"):
                continue
            if c is None or getattr(c, "memory_mode", "dynamic") != "dynamic":
                raise ValueError("dynamic components required")
            p = Path(c.path).resolve()
            ident = stamp(p)
            if p.suffix.lower() != ".safetensors" or p in self.stamps:
                raise ValueError("unexpected checkpoint")
            if getattr(c, "signature", None) != (ident[2], ident[4]):
                raise ValueError("checkpoint signature changed")
            self.paths[name] = p
            self.stamps[p] = ident
        self.limit = min(limits, default=0)
        self.dit = self.paths["model"]
        self.encoder = kw["clip"]
        self.size = max(s[-1] for s in self.stamps.values())
        vm = psutil.virtual_memory()
        self.peak = vm.percent
        self.reserve = max(4 * GIB, min(vm.total // 8, 8 * GIB))
        self.dit_reserve = max(10 * GIB, vm.total // 5)
        self.free = headroom(self.limit)
        # Qwen is loaded by the normal path for clip 1 in either case.
        # Decide on additional prompts once the first pass has completed.
        self.keep_dit = (
            vm.total > 32 * GIB
            and self.free >= self.size + self.dit_reserve + 5 * GIB
            and os.getenv("SPAGHUI_H3_PROMPTS_ONLY") != "1"
        )
        self.extra_limit = MAX_EXTRA if self.keep_dit else min(SMALL_EXTRA, MAX_EXTRA)
        self.dit_pressure = threading.Event()
        self.pressure = threading.Event()
        self.done = threading.Event()
        self.monitor = threading.Thread(target=self.measure, name="H3 batch RAM guard", daemon=True)
        self.clean_start = False
        self.prompts = []
        self.ready = {}
        self.index = -1
        self.images = ()
        self.future = []
        self.features = None
        self.expected = None
        self.handle = None
        self.reader = None
        self.text_hits = self.dit_hits = 0
        self.disabled = False

    def measure(self):
        import psutil

        while not self.done.wait(0.25):
            try:
                vm = psutil.virtual_memory()
            except (OSError, psutil.Error):
                self.pressure.set()
                self.dit_pressure.set()
                return
            self.peak = max(self.peak, vm.percent)
            if vm.available < self.dit_reserve:
                self.dit_pressure.set()
            if vm.available < self.reserve:
                # The worker may flag pressure, never unmap a model in use.
                self.pressure.set()

    def room(self, need=0, *, dit=False):
        try:
            if self.pressure.is_set() or (dit and self.dit_pressure.is_set()):
                return False
            floor = self.dit_reserve if dit else self.reserve
            return headroom(self.limit) >= floor + need
        except (OSError, ValueError):
            return False

    def drop_dit(self, why):
        # Existing prompt tensors are small and still valid. Re-encoding
        # them would reload Qwen just when the system has little free RAM.
        self.keep_dit = False
        self.close()
        self.log.debug("%s mode=prompts_only reason=%s", TAG, why)

    def valid(self):
        try:
            return all(stamp(p) == s for p, s in self.stamps.items())
        except OSError:
            return False

    def close(self):
        if self.handle is not None:
            self.reader = None
            self.handle.close()
            self.handle = None

    def stop(self, why):
        if not self.disabled:
            self.disabled = True
            self.log.debug("%s fallback=normal reason=%s", TAG, why)
        self.ready.clear()
        self.images = ()
        self.close()


def active():
    b = ACTIVE.get()
    if b is not None and b.owner == threading.get_ident():
        return b


def current():
    b = active()
    if b is not None and not b.disabled:
        return b


def start_batch(original):
    @wraps(original)
    def begin(*args, **kw):
        result = original(*args, **kw)
        b = current()
        if b:
            manifest, resume = result
            b.clean_start = not resume and not any(
                s.get("computed") for s in manifest.get("segments", [])
            )
        return result

    return begin


def plan_batch(original):
    @wraps(original)
    def plan(clips, ref_audios, overlap_frames=0):
        result = original(clips, ref_audios, overlap_frames=overlap_frames)
        b = current()
        if b:
            if (
                not b.clean_start
                or not 2 <= len(clips) <= 4
                or any(a is not None for a in ref_audios)
                or any(
                    c.get("validated")
                    or any((c.get("local_refs") or {}).get(k) for k in ("images", "videos", "audios"))
                    for c in clips
                )
            ):
                b.stop("requires 2-4 fresh clips with shared images")
            else:
                b.prompts = [c["prompt"] for c in clips]
        return result

    return plan


def condition(original):
    @wraps(original)
    def build(
        clip,
        vae,
        prompt,
        width,
        height,
        frame_count,
        ref_items,
        ref_blocks,
        active_picture_slots,
        active_video_slots,
        active_audio_slots=None,
        audio_native_offset=0,
    ):
        from .. import extender as ext

        b = current()
        if b:
            b.index += 1
            i = b.index
            if (
                i >= len(b.prompts)
                or prompt != b.prompts[i]
                or clip is not b.encoder
                or not ref_items
                or any(x.get("type") != "image" for x in ref_items)
                or active_audio_slots
                or audio_native_offset
                or active_video_slots
                or len(ref_items) != len(active_picture_slots)
                or not b.valid()
            ):
                b.stop("different inputs or checkpoint")
            else:
                images = tuple(x["data"] for x in ref_items)
                b.expected = ext._remap_numbered_tags(prompt, active_picture_slots, [])
                if i == 0:
                    b.images = images
                    b.future = [
                        ext._remap_numbered_tags(s, active_picture_slots, []) for s in b.prompts[1:]
                    ]
                elif (
                    len(images) != len(b.images)
                    or any(x is not y for x, y in zip(images, b.images))
                    or i not in b.ready
                    or b.ready[i][0] != b.expected
                ):
                    b.stop("reference or prompt changed")
        try:
            return original(
                clip,
                vae,
                prompt,
                width,
                height,
                frame_count,
                ref_items,
                ref_blocks,
                active_picture_slots,
                active_video_slots,
                active_audio_slots,
                audio_native_offset,
            )
        finally:
            if b:
                b.expected = b.features = None
                b.future = []

    return build


def text_run(original):
    @wraps(original)
    def run(self, rt, prompt, features_for, media):
        b = current()
        if b:
            if not media or self is not b.encoder or b.expected != prompt:
                b.stop("unexpected encoder call")
            elif b.index in b.ready:
                _, result, tags = b.ready.pop(b.index)
                b.text_hits += 1
                b.log.debug("%s prompt=%d prepared=True", TAG, b.index + 1)
                return result, tags
            elif b.index == 0 and b.future:

                def shared(feature):
                    b.features = features_for(feature)
                    return b.features

                return original(self, rt, prompt, shared, media)
            else:
                b.stop("uncached encoder call")
        return original(self, rt, prompt, features_for, media)

    return run


def encode_prompts(tower, layout, device, **kw):
    from diffusion.minimax_h3 import multimodal

    original = multimodal.encode_images
    import torch
    from diffusion.minimax_h3.text_encoder import H3TextTower, TextLayer

    b = current()
    if b is None or b.features is None or not b.future:
        return original(tower, layout, device, **kw)
    if (
        torch.is_grad_enabled()
        or type(tower) is not H3TextTower
        or tower.training
        or any(type(layer) is not TextLayer for layer in tower.layers)
    ):
        b.stop("unsupported text tower")
        return original(tower, layout, device, **kw)

    # Independent sequences, positions and causal attention. Never concatenate
    # prompts. Reuse each layer before the normal offload hook releases it.
    plans = []
    estimate = 0
    for prompt in b.future:
        try:
            later = multimodal.image_layout(prompt, [], media=b.features)
        except ValueError:
            b.stop("defer prompt validation")
            return original(tower, layout, device, **kw)
        count = later[0].numel()
        estimate += count * (
            tower.spec.width * torch.empty((), dtype=tower.compute_dtype, device="meta").element_size()
            + 8
        )
        plans.append(later)
    if estimate > b.extra_limit or not b.room(estimate):
        b.stop("prompt cache limit or low RAM")
        return original(tower, layout, device, **kw)
    if torch.device(device).type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        if free < 512 * MIB + 4 * estimate:
            b.stop("low VRAM for extra sequences")
            return original(tower, layout, device, **kw)
    states = []
    for ids, positions, tags, spans in plans:
        x = tower.embedding(ids.to(device)).to(tower.compute_dtype)
        for a, z, merged, _ in spans:
            x[a:z] = merged.to(x)
        cos, sin = multimodal.multimodal_rope(positions.to(device), tower.spec)
        states.append([x, cos, sin, tags, spans])
    del x
    processed = 0

    def peer_forward(index):
        def after(layer, args, output):
            nonlocal processed
            if index != processed:
                raise RuntimeError("Unexpected H3 text layer order")
            for state in states:
                # Direct forward avoids re-entering the loading hooks.
                y = layer.forward(state[0], state[1], state[2])
                if index < 3:
                    for a, z, _, deep in state[4]:
                        y[a:z] += deep[index].to(y)
                state[0] = y
            processed += 1

        return after

    with ExitStack() as hooks:
        for index, layer in enumerate(tower.layers):
            handle = layer.register_forward_hook(peer_forward(index), prepend=True)
            hooks.callback(handle.remove)
        first = original(tower, layout, device, **kw)
    if processed != len(tower.layers):
        b.stop("incomplete text pass")
        return first
    used = 0
    for i, (prompt, state) in enumerate(zip(b.future, states), 1):
        out, tags = state[0], state[3]
        used += out.nbytes + tags.nbytes
        if not torch.isfinite(out).all() or used > b.extra_limit or not b.room(out.nbytes + tags.nbytes):
            b.stop("invalid or over-budget prompt")
            return first
        b.ready[i] = prompt, out.unsqueeze(0).cpu().contiguous(), tags.cpu()
    b.log.debug("%s prompts=%d extra=%.1fMiB layers=%d", TAG, len(states) + 1, used / MIB, processed)
    return first


@contextmanager
def open_dit(path):
    from diffusion.minimax_h3.safetensors_io import open_h3_checkpoint

    b = current()
    if b and b.keep_dit and (b.ready or b.reader is not None):
        if Path(path).resolve() != b.dit or not b.valid():
            b.stop("checkpoint changed")
        elif not b.room(0 if b.reader is not None else b.stamps[b.dit][-1] + 5 * GIB, dit=True):
            b.drop_dit("low RAM before DiT")
        else:
            if b.reader is None:
                with ExitStack() as opening:
                    b.reader = opening.enter_context(open_h3_checkpoint(path))
                    b.handle = opening.pop_all()
            else:
                b.dit_hits += 1
            yield b.reader
            return
    with open_h3_checkpoint(path) as reader:
        yield reader


def after_dit(model):
    b = current()
    if not b or b.handle is None:
        return
    weights = getattr(model, "_h3_file_weights", None)
    if not b.ready:
        b.close()
    elif not weights or weights.failed or weights.sent < b.stamps[b.dit][-1] // 2:
        b.drop_dit("insufficient file streaming")
    else:
        before_decoder()


def before_decoder():
    b = current()
    if b and b.handle is not None and not b.room(4 * GIB, dit=True):
        b.drop_dit("low RAM before decoder")


def full_batch(original):
    @wraps(original)
    def extend(self, *args, **kw):
        if os.getenv("SPAGHUI_H3_BATCH", "1") == "0":
            return original(self, *args, **kw)
        if (
            ACTIVE.get() is not None
            or kw.get("run_mode") != "full_batch"
            or kw.get("generation_mode", "ref2va") != "ref2va"
            or not kw.get("motion_context", True)
            or kw.get("refine_enabled", False)
        ):
            return original(self, *args, **kw)
        from studio_log import log

        try:
            b = Batch(kw, log)
            b.monitor.start()
        except (
            AttributeError,
            ImportError,
            OSError,
            TypeError,
            ValueError,
            RuntimeError,
            OverflowError,
        ) as err:
            log.debug("%s fallback=normal reason=%s", TAG, err)
            return original(self, *args, **kw)
        token = ACTIVE.set(b)
        ok = False
        try:
            result = original(self, *args, **kw)
            ok = True
            return result
        finally:
            ACTIVE.reset(token)
            try:
                b.ready.clear()
                b.images = ()
                b.close()
            finally:
                b.done.set()
                b.monitor.join()

                log.info(
                    "%s · %s · prepared=%d · DiT reuse=%d · peak system RAM=%.1f%%",
                    TAG,
                    "done" if ok else "partial",
                    b.text_hits,
                    b.dit_hits,
                    b.peak,
                )

    return extend


def load_model(loader, reader, component, device, **kwargs):
    try:
        from diffusion.minimax_h3.weight_stream import load_streamable
    except ModuleNotFoundError as exc:
        if exc.name != "diffusion.minimax_h3.weight_stream":
            raise
        return loader(reader, **kwargs)

    return load_streamable(loader, reader, component, device, **kwargs)
