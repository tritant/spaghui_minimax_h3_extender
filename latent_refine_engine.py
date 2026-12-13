from __future__ import annotations

from .native import services as spaghui

from .latent_upscaler import upscale_video_latent
from .motion_context_ram import _streams_from_latent


def upscale_for_refine(sampled, scale: float, progress=None):
    """Upscale only H3 video latent; preserve first-pass audio exactly."""
    video, audio = _streams_from_latent(sampled, "samples")
    up_video, width, height = upscale_video_latent(video, scale, progress=progress)
    audio = audio.to(device=spaghui.intermediate_device())
    up_video = up_video.to(device=audio.device)
    latent = sampled.copy()
    latent["samples"] = spaghui.AVSamples((up_video, audio))
    return latent, width, height, audio


def preserve_first_pass_audio(refined, first_pass_audio):
    video, _ = _streams_from_latent(refined, "samples")
    out = refined.copy()
    out["samples"] = spaghui.AVSamples(
        (video, first_pass_audio.to(device=video.device))
    )
    return out
