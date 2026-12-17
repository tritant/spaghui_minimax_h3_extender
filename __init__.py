"""MiniMax H3 Extender â€” native SpaghUI pack.

The original Extender sources run unchanged except where they called ComfyUI;
those calls now use SpaghUI's native H3 engine and services (see ``native/``).
"""
__version__ = "1.2.7"

from .native.nodes import declare
from .native.services import forward_extender_logs

# The original Extender logs with Python logging, which ComfyUI prints; show it in SpaghUI's console too.
forward_extender_logs()
from .native.services import ROUTES
from .extender import MiniMaxH3Extender
from .motion_context_disk import MiniMaxH3MotionContextDiskFinalDecode
from .prompt_bridge import MiniMaxH3PromptPackBridge
from .reference_bridge import MiniMaxH3ReferencePackBridge
from .node import MiniMaxH3TailFromLatent

# SpaghUI loads video files itself, so the original fps sockets are filled from the video.
_VIDEO_REFS = {f"ref_video_{i}": (f"ref_video_fps_{i}", f"ref_video_audio_{i}") for i in (1, 2, 3)}

NODES = {
    "h3_extender": declare(
        "h3_extender", MiniMaxH3Extender, "MiniMax H3 Extender", icon="â–¶",
        description="Clip-by-clip or full-batch MiniMax H3 sequence generation with Motion Context, references and Refine.",
        vae_kinds={"vae": "video", "audio_vae": "audio"},
        video_inputs={k: (fps, None) for k, (fps, _) in _VIDEO_REFS.items()},
        labels={"clip": "Text encoder", "vae": "Video VAE", "audio_vae": "Audio VAE", "model": "Ref2VA model",
                "fl2va_model": "FL2VA model"},
        dynamic_port_pattern=r"^(?<group>ref_video|ref_audio)(?:_audio)?_(?<index>\d+)$",
    ),
    "h3_extender_final_decode": declare(
        "h3_extender_final_decode", MiniMaxH3MotionContextDiskFinalDecode, "MiniMax H3 Extender Final Decode / Preview", icon="â–£",
        description="Decode, join and export the Extender cache to a video file, with optional Face Refine.",
        vae_kinds={"vae": "video", "audio_vae": "audio"},
        outputs_hidden=("editor_batch",),
        labels={"vae": "Video VAE", "audio_vae": "Audio VAE", "cache": "Cache"},
    ),
    "h3_prompt_pack_bridge": declare(
        "h3_prompt_pack_bridge", MiniMaxH3PromptPackBridge, "MiniMax H3 Prompt Pack Bridge", icon="T",
        dynamic_port_pattern=r"^(?<group>prompt)_(?<index>\d+)$",
        # The original bridge is an ordered list; the Reference bridge and the Extender's
        # reference slots keep their numbers (<Picture 3> stays Picture 3).
        compact_dynamic_ports=True,
    ),
    "h3_reference_pack_bridge": declare(
        "h3_reference_pack_bridge", MiniMaxH3ReferencePackBridge, "MiniMax H3 Reference Pack Bridge", icon="â–¦",
        dynamic_port_pattern=r"^(?<group>ref)_(?<index>\d+)$",
    ),
    "h3_tail_from_latent": declare(
        "h3_tail_from_latent", MiniMaxH3TailFromLatent, "MiniMax H3 Tail From Latent", icon="â—§",
        vae_kinds={"vae": "video", "audio_vae": "audio"},
    ),
}

WEB_MODULES = {}

