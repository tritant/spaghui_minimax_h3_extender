"""Conversions between SpaghUI graph values and the formats the original code uses."""
import json
import subprocess

import numpy as np
import torch


# ------------------------------------------------------------------- images

def image_to_tensor(value):
    """PIL image or SpaghUI image sequence -> float [frames,H,W,3]."""
    from PIL import Image
    from graph_values import Series
    if value is None:
        return None
    if isinstance(value, Image.Image):
        frames = [value]
    elif isinstance(value, Series):
        frames = list(value)
    elif torch.is_tensor(value):
        return value
    else:
        raise ValueError('Expected an image or an image sequence.')
    arrays = [np.asarray(f.convert('RGB'), dtype=np.float32) / 255.0 for f in frames]
    return torch.from_numpy(np.stack(arrays))


def tensor_to_images(tensor):
    """float [frames,H,W,C] -> PIL image (one frame) or SpaghUI Series."""
    from PIL import Image
    from graph_values import Series
    if tensor is None:
        return None
    array = tensor.detach().float().cpu().clamp(0, 1).numpy()
    if array.ndim == 3:
        array = array[None]
    frames = (array * 255).round().astype(np.uint8)
    if frames.shape[-1] == 1:
        frames = np.repeat(frames, 3, axis=-1)

    def item(index):
        return Image.fromarray(frames[index][..., :3], 'RGB')
    return item(0) if len(frames) == 1 else Series(len(frames), item)


# -------------------------------------------------------------------- audio

def audio_to_dict(value):
    """SpaghUI Audio -> {'waveform': [1,C,L], 'sample_rate': rate}."""
    from sound_values import Audio
    if value is None or isinstance(value, dict):
        return value
    if not isinstance(value, Audio):
        raise ValueError('Expected an audio value.')
    return {'waveform': torch.from_numpy(np.ascontiguousarray(value.samples, dtype=np.float32))[None],
            'sample_rate': int(value.rate)}


def dict_to_audio(value):
    from sound_values import Audio
    if value is None:
        return None
    waveform = value['waveform']
    if waveform.ndim == 3:
        waveform = waveform[0]
    return Audio(waveform.detach().float().cpu().numpy().copy(), int(value['sample_rate']))


# -------------------------------------------------------------------- video

def _video_class():
    from dataclasses import dataclass
    from diffusion.minimax_h3.reference_input import VideoReferenceFile

    @dataclass(frozen=True)
    class NativeVideo(VideoReferenceFile):
        """SpaghUI's file video value, with the file-video calls the original code makes."""

        def get_stream_source(self):
            return str(self.path)

        def _probe(self):
            import cv2
            capture = cv2.VideoCapture(str(self.path))
            try:
                return (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                        float(capture.get(cv2.CAP_PROP_FPS)))
            finally:
                capture.release()

        def get_dimensions(self):
            width, height, _ = self._probe()
            return width, height

        def get_frame_rate(self):
            return self._probe()[2]

        def save_to(self, path, **kwargs):
            import shutil
            shutil.copyfile(self.path, path)
    return NativeVideo


_NATIVE_VIDEO = None


def native_video(path, include_audio=True):
    global _NATIVE_VIDEO
    from pathlib import Path
    if _NATIVE_VIDEO is None:
        _NATIVE_VIDEO = _video_class()
    return _NATIVE_VIDEO(Path(path), include_audio)


def video_file(value):
    from diffusion.minimax_h3.reference_input import VideoReferenceFile
    if value is None:
        return None
    if isinstance(value, VideoReferenceFile):
        return native_video(value.path, value.include_audio)
    raise ValueError('Connect a file-backed video (Load Video Reference).')


def _ffmpeg():
    from ..motion_context_disk import _find_ffmpeg
    return _find_ffmpeg()


def video_frames(value):
    """Video value -> (IMAGE frames [N,H,W,3], fps, AUDIO or None)."""
    from diffusion.minimax_h3.reference_input import VideoReferenceFile
    from graph_values import Series
    if value is None:
        return None, None, None
    if isinstance(value, Series):
        return image_to_tensor(value), 24.0, None
    if not isinstance(value, VideoReferenceFile):
        raise ValueError('Expected a video or an image sequence.')
    ffmpeg = _ffmpeg()
    probe = subprocess.run([ffmpeg, '-hide_banner', '-i', str(value.path)], capture_output=True, text=True)
    import re
    found = re.search(r'Stream #.*Video:.*?(\d{2,5})x(\d{2,5}).*?(\d+(?:\.\d+)?) fps', probe.stderr)
    if not found:
        raise ValueError(f'Cannot read video stream: {value.path}')
    width, height, fps = int(found.group(1)), int(found.group(2)), float(found.group(3))
    raw = subprocess.run([ffmpeg, '-v', 'error', '-i', str(value.path), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                         capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, height, width, 3)
    images = torch.from_numpy(frames.astype(np.float32) / 255.0)
    audio = None
    if value.include_audio:
        pcm = subprocess.run([ffmpeg, '-v', 'error', '-i', str(value.path), '-vn', '-ac', '2', '-ar', '32000',
                              '-f', 'f32le', '-'], capture_output=True).stdout
        if pcm:
            samples = np.frombuffer(pcm, dtype=np.float32).reshape(-1, 2).T.copy()
            audio = {'waveform': torch.from_numpy(samples)[None], 'sample_rate': 32000}
    return images, fps, audio


# ------------------------------------------------------------------ latents

def latent_to_dict(value):
    """SpaghUI AVLatent -> {'samples': AVSamples((video, audio))}."""
    from diffusion.minimax_h3.values import AVLatent
    from .services import AVSamples
    if value is None or isinstance(value, dict):
        return value
    if not isinstance(value, AVLatent):
        raise ValueError('Connect a MiniMax H3 AV latent.')
    if value.video is None:
        g = value.geometry
        video = torch.zeros(g.video_shape)
        audio = torch.zeros(g.audio_shape)
    else:
        video, audio = value.video, value.audio
    return {'samples': AVSamples((video, audio))}


def dict_to_latent(value):
    from diffusion.minimax_h3.values import AVLatent
    from .models import _geometry
    if value is None:
        return None
    video, audio = value['samples'].unbind()
    video, audio = video[:1].float().cpu(), audio[:1].float().cpu()
    return AVLatent(_geometry(video), video, audio)


def dumps(value):
    return json.dumps(value, ensure_ascii=False)
