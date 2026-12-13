"""Generalized MiniMax H3 sampling on top of SpaghUI's native DiT.

SpaghUI's own sampler handles T2VA, FL2VA (first/last frame) and Ref2VA as
separate modes. The Extender needs them combined: clean keyframes anywhere on
the target timeline (motion context), clean guide audio aligned on that
timeline, identity references, and partial denoise for refinement.

Packed sequence, batch size one:
    text | keyframe video/audio | references | target audio | target video

Rotary time is counted in 40 Hz audio-latent units; one pixel frame at 24 fps
is 5/3 unit. References occupy time ahead of the target, so the target origin
and every keyframe move forward by the reference span.

Modulation banks (row id = bank * 3 + modality tag):
    0 noisy video time · 1 noisy audio time · 2 visual guide time · 3 clean.
"""
from dataclasses import dataclass
import math

import torch

FRAME_RESCALE = 40 / 24
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
VISUAL_GUIDE_TIME = .999


@dataclass(frozen=True)
class VideoKeyframe:
    """Clean video latent [1,24,T,H,W] anchored at a target pixel frame."""
    frame: float
    latent: torch.Tensor


@dataclass(frozen=True)
class AudioKeyframe:
    """Clean stereo audio latent [1,32,2,T] starting at a target pixel frame."""
    frame: float
    latent: torch.Tensor


def video_t_offsets(count):
    """Pixel-frame offset of each latent frame: 0, 1, 5, 9, 13, 17, ..."""
    offsets, acc = [], 0
    for k in range(count):
        offsets.append(acc)
        acc += FRAME_PER_TOKEN[k % 5]
    return offsets


def pixel_frames(latent_t):
    return sum(FRAME_PER_TOKEN[k % 5] for k in range(latent_t))


def _axis(size, area, device):
    return 16 * (1 - size / area) + torch.arange(size // 2, device=device, dtype=torch.float64) * (32 * size / area / (size // 2))


def _video_grid(latent_t, h, w, origin, device):
    area = math.sqrt(h * w)
    ys, xs = _axis(h, area, device), _axis(w, area, device)
    ts = origin + torch.tensor(video_t_offsets(latent_t), device=device, dtype=torch.float64) * FRAME_RESCALE
    return torch.stack(torch.meshgrid(ts, ys, xs, indexing='ij'), dim=-1).reshape(-1, 3), xs


def _audio_grid(origin, count, low, high, device):
    p = torch.zeros(2, count, 3, device=device, dtype=torch.float64)
    p[:, :, 0] = origin + torch.arange(count, device=device, dtype=torch.float64)
    p[0, :, 2], p[1, :, 2] = low, high
    return p.reshape(-1, 3)


def prepare_keyframes(keyframes, seed):
    """Pack keyframes on CPU once per sampling run.

    Visual keyframes get the same tiny augmentation as SpaghUI's endpoint
    guides; each keyframe restarts the seed stream. Audio stays clean.
    """
    from diffusion.minimax_h3.packing import video_to_rows, audio_to_rows
    packed = []
    for kf in keyframes:
        z = kf.latent
        if not isinstance(z, torch.Tensor) or not z.is_floating_point() or not torch.isfinite(z).all():
            raise ValueError('Invalid H3 keyframe latent.')
        if isinstance(kf, VideoKeyframe):
            rows = video_to_rows(z.detach().float().cpu())
            noise = torch.randn(rows.shape, generator=torch.Generator(device='cpu').manual_seed(seed))
            packed.append(('video', float(kf.frame), tuple(z.shape), rows * VISUAL_GUIDE_TIME + noise * (1 - VISUAL_GUIDE_TIME)))
        elif isinstance(kf, AudioKeyframe):
            packed.append(('audio', float(kf.frame), tuple(z.shape), audio_to_rows(z.detach().float().cpu())))
        else:
            raise ValueError('Unknown H3 keyframe kind.')
    return tuple(packed)


def layout(nt, video_shape, audio_t, keyframes=(), references=(), *, device='cpu'):
    """Return positions [S,3] and ordered guide segments (kind, rows, bank).

    ``keyframes`` come from prepare_keyframes; ``references`` are SpaghUI
    LatentReference values from prepare_clean_media.
    """
    _, _, t, h, w = video_shape
    if min(nt, t, h, w, audio_t) < 1 or h % 2 or w % 2:
        raise ValueError('Invalid H3 target geometry.')
    text = torch.zeros(nt, 3, device=device, dtype=torch.float64)
    text[:, 0] = torch.arange(nt, device=device, dtype=torch.float64)
    positions, segments = [text], []
    cursor = float(nt)
    if references:
        from diffusion.minimax_h3.media_references import reference_layout
        # Reuse the native reference geometry; read back where it puts the target.
        probe_v, probe_xs = _video_grid(t, h, w, cursor, device)
        probe_a = _audio_grid(cursor, audio_t, float(probe_xs[0]), float(probe_xs[-1]), device)
        probe = torch.cat((text, probe_a, probe_v)).float()
        packed, ref_segments = reference_layout(probe, nt, references)
        ref_count = sum(len(r) for _, r in ref_segments)
        ref_positions = packed[nt:nt + ref_count].double()
        cursor = float(packed[nt + ref_count, 0])
    target_v, xs = _video_grid(t, h, w, cursor, device)
    low, high = float(xs[0]), float(xs[-1])
    for kind, frame, shape, rows in keyframes:
        origin = cursor + FRAME_RESCALE * frame
        if kind == 'video':
            if shape[0] != 1 or shape[1] != 24 or tuple(shape[3:]) != (h, w):
                raise ValueError(f'Keyframe latent {tuple(shape[3:])} does not match the target {(h, w)}.')
            grid, _ = _video_grid(shape[2], h, w, origin, device)
            positions.append(grid)
            segments.append(('video', rows, 2))
        else:
            positions.append(_audio_grid(origin, shape[-1], low, high, device))
            segments.append(('audio', rows, 3))
    if references:
        positions.append(ref_positions)
        segments.extend((kind, rows, 2 if kind == 'video' else 3) for kind, rows in ref_segments)
    positions.append(_audio_grid(cursor, audio_t, low, high, device))
    positions.append(target_v)
    return torch.cat(positions).float(), segments


def forward(dit, video, audio, text, sigma_v, sigma_a, *, keyframes=(), references=(), text_tags=None,
            audio_held=False, check=lambda: None, progress=lambda i, n: None):
    """Velocity prediction for the target streams; ``text`` is already refined.

    ``audio_held``: the target audio is fixed (fully preserved); its rows carry the
    clean timestep, as a zero audio denoise mask does in the reference model.
    """
    from diffusion.minimax_h3.packing import video_to_rows, audio_to_rows, rows_to_video, rows_to_audio
    from diffusion.minimax_h3.layers import token_spans, interpolate_curve
    if not (math.isfinite(sigma_v) and math.isfinite(sigma_a) and 0 <= sigma_v <= 1 and 0 <= sigma_a <= 1):
        raise ValueError('Invalid AV sigmas.')
    if video.device != audio.device or text.device != video.device:
        raise ValueError('All H3 inputs must be on the same device.')
    if text.ndim != 2 or text.shape[1] != dit.config.hidden or not text.shape[0]:
        raise ValueError('Invalid refined H3 text states.')
    check()
    device = video.device
    text = text.to(dit.compute_dtype)
    vr, ar = video_to_rows(video.float()), audio_to_rows(audio.float())
    nt, na, nv = len(text), len(ar), len(vr)
    positions, guides = layout(nt, video.shape, audio.shape[-1], keyframes, references, device=device)
    ng = sum(len(r) for _, r, _ in guides)
    rows = text.new_empty((nt + ng + na + nv, dit.config.hidden))
    rows[:nt].copy_(text)
    offset = nt
    for kind, segment in [*((k, r) for k, r, _ in guides), ('audio', ar), ('video', vr)]:
        head = dit.audio_in if kind == 'audio' else dit.video_in
        for a, b in token_spans(len(segment)):
            projected = head(segment[a:b].to(device=device, dtype=torch.float32))
            rows[offset + a:offset + b].copy_(projected)
            del projected
        offset += len(segment)
    angles = (positions.unsqueeze(-1) * dit.inv_freq.float()).flatten(1)
    del positions, vr, ar
    times = torch.tensor([1 - sigma_v, 1 - sigma_a, max(1 - sigma_v, VISUAL_GUIDE_TIME), 1.], device=device, dtype=torch.float32)
    ids = torch.empty(nt + ng + na + nv, device=device, dtype=torch.long)
    if text_tags is None:
        ids[:nt] = 1
    else:
        if tuple(text_tags.shape) != (nt,) or text_tags.dtype != torch.long or not bool(((text_tags == 0) | (text_tags == 1)).all()):
            raise ValueError('Invalid Qwen visual/text modality tags.')
        ids[:nt] = text_tags.to(device)
    offset = nt
    for kind, r, bank in guides:
        ids[offset:offset + len(r)] = bank * 3 + (2 if kind == 'audio' else 0)
        offset += len(r)
    ids[nt + ng:nt + ng + na] = 11 if audio_held else 5
    ids[nt + ng + na:] = 0
    del guides
    hidden = dit.stack(rows, times, ids, angles, check=check, progress=progress)
    del rows, ids, angles
    check()
    mod = dit.final_mod(interpolate_curve(dit.stack.time_table, times[:2])).reshape(2, 2, dit.config.hidden)

    def output(segment, index, head):
        shift, scale = mod[index].unbind(0)
        result = segment.new_empty((len(segment), head.out_features), dtype=torch.float32)
        for a, b in token_spans(len(segment)):
            x = dit.final_norm(segment[a:b]).float()
            x.mul_(1 + scale.float()).add_(shift.float())
            result[a:b].copy_(head(x))
        return result
    dv = output(hidden[-nv:], 0, dit.video_out)
    da = output(hidden[nt + ng:nt + ng + na], 1, dit.audio_out)
    return -rows_to_video(dv, video.shape), -rows_to_audio(da)


def schedule(steps, denoise=1.0):
    """SpaghUI's simple H3 schedule; partial denoise keeps the low-noise tail."""
    from diffusion.minimax_h3.sampling import simple_sigmas
    steps = max(1, int(steps))
    denoise = float(denoise)
    if not 0 < denoise <= 1:
        raise ValueError('Denoise must be in (0, 1].')
    if denoise >= 1:
        return simple_sigmas(steps)
    return simple_sigmas(max(steps, int(steps / denoise)))[-(steps + 1):]
