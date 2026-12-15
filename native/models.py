"""SpaghUI's native H3 components behind the calls the Extender makes.

The original code talks to a diffusion model, a text encoder ("clip"), a video
VAE and an audio VAE using ComfyUI's value formats:

* IMAGE: float [frames, height, width, 3] in [0, 1]
* video latent: [1, 24, T, H/16, W/16]; audio latent: [1, 32, 2, T]
* conditioning: [[embeddings [1, tokens, 5120], {options}]]

These wrappers keep those formats and run SpaghUI's own loaders, residency
manager and cancellation underneath.
"""
from dataclasses import dataclass, replace

import torch

from .services import checkpoint, runtime

MIB = 2 ** 20


def _operation(component, name, loader, workspace):
    """Context: load one H3 sub-model through SpaghUI's runtime."""
    from contextlib import contextmanager

    @contextmanager
    def run():
        from diffusion.minimax_h3.backend import clear_other_models, residency
        from diffusion.minimax_h3.safetensors_io import open_h3_checkpoint
        rt = runtime()
        try:
            with rt.operation(component, checkpoint()) as check:
                clear_other_models(rt)
                with open_h3_checkpoint(component.path) as ckpt:
                    model = loader(ckpt, check)
                with residency(rt, component, model, name, workspace, check):
                    yield model, rt.memory.device, check
                del model
        finally:
            release_cuda_cache()
    return run()


def release_cuda_cache():
    """Weights are already parked by SpaghUI's residency manager; return the idle
    CUDA allocator cache, as SpaghUI's own H3 decode does after finishing."""
    from .services import soft_empty_cache
    soft_empty_cache()


# -------------------------------------------------------------------- model

@dataclass(frozen=True)
class H3Model:
    """A SpaghUI H3 diffusion checkpoint plus its LoRA stack."""
    component: object

    def clone(self):
        return self

    def get_model_object(self, name):
        return None

    def with_lora(self, path, strength):
        from pathlib import Path
        from diffusion.values import LoraAdapter
        path = Path(path)
        stamp = path.stat()
        adapter = LoraAdapter(path, (stamp.st_mtime_ns, stamp.st_ctime_ns, stamp.st_size), float(strength))
        return H3Model(replace(self.component, loras=(*self.component.loras, adapter)))


def as_model(value):
    from diffusion.values import component
    if value is None or isinstance(value, H3Model):
        return value
    model = component(value, 'diffusion_model')
    if model.family != 'minimax_h3':
        raise ValueError('Connect a MiniMax H3 diffusion model.')
    return H3Model(model)


# ------------------------------------------------------------- text encoder

@dataclass(frozen=True)
class H3TextEncoder:
    component: object

    def tokenize(self, text, images=None, minimax_ref_items=None, **kwargs):
        return {'prompt': str(text), 'images': list(images or []), 'items': list(minimax_ref_items or [])}

    def encode_from_tokens_scheduled(self, tokens, **kwargs):
        prompt, images, items = tokens['prompt'], tokens['images'], tokens['items']
        if items:
            embeddings, tags = self._encode_media(prompt, items)
        elif images:
            embeddings, tags = self._encode_images(prompt, images)
        else:
            from diffusion.minimax_h3.backend import backend
            rt = runtime()
            embeddings = backend.encode(rt, self.component, prompt, checkpoint())
            if embeddings.ndim == 2:
                embeddings = embeddings.unsqueeze(0)
            tags = None
        return [[embeddings, {'minimax_text_tags': tags}]]

    def _encode(self, prompt, features_for, *, media):
        from diffusion.minimax_h3.backend import clear_other_models, residency
        from diffusion.minimax_h3.safetensors_io import open_h3_checkpoint
        from diffusion.minimax_h3.vision import load_vision
        from diffusion.minimax_h3.text_encoder import load_text_tower
        from diffusion.minimax_h3.multimodal import image_layout, encode_images
        rt = runtime()
        try:
            return self._encode_run(rt, prompt, features_for, media)
        finally:
            release_cuda_cache()

    def _encode_run(self, rt, prompt, features_for, media):
        from diffusion.minimax_h3.backend import clear_other_models, residency
        from diffusion.minimax_h3.safetensors_io import open_h3_checkpoint
        from diffusion.minimax_h3.vision import load_vision
        from diffusion.minimax_h3.text_encoder import load_text_tower
        from diffusion.minimax_h3.multimodal import image_layout, encode_images
        with rt.operation(self.component, checkpoint()) as check:
            clear_other_models(rt)
            device = rt.memory.device
            cuda = torch.device(device).type == 'cuda'
            dtype = torch.bfloat16 if cuda else torch.float32
            if cuda:
                torch.cuda.empty_cache()
            with open_h3_checkpoint(self.component.path) as ckpt:
                vision = load_vision(ckpt, dtype=dtype)
                with residency(rt, self.component, vision, 'h3_extender_vision', 512 * MIB, check):
                    def feature(frames, max_pixels):
                        from diffusion.minimax_h3.vision import patchify
                        check()
                        patches, grid = patchify(frames, max_pixels=max_pixels)
                        merged, deep = vision(patches.to(device), grid)
                        return merged.cpu(), tuple(z.cpu() for z in deep), grid
                    built = features_for(feature)
                del vision
                if cuda:
                    torch.cuda.empty_cache()
                tower = load_text_tower(ckpt, dtype=dtype, check=check)
            layout = image_layout(prompt, [] if media else built, media=built if media else None)
            with residency(rt, self.component, tower, 'h3_extender_text', 512 * MIB, check):
                result, tags = encode_images(tower, layout, device, progress=lambda i, n: check())
                if not torch.isfinite(result).all():
                    raise ValueError('Nonfinite H3 conditioning.')
                return result.unsqueeze(0).cpu().contiguous(), tags.cpu()

    def _encode_images(self, prompt, images):
        """FL2VA: endpoint pictures presented to Qwen as <Picture N>."""
        def features(feature):
            return [feature(image[:1].float().cpu().clamp(0, 1), 1024 * 1024) for image in images]
        return self._encode(prompt, features, media=False)

    def _encode_media(self, prompt, items):
        """Ref2VA: images, timed video frame pairs and audio placeholders."""
        units = sum(1 if i.get('type') == 'image' else (len(i.get('data')) + 1) // 2 if i.get('type') == 'video' else 0
                    for i in items)
        max_pixels = min(1024 * 1024, max(1024, (3000 // max(1, units)) * 1024))

        def features(feature):
            media = []
            for item in items:
                kind = item.get('type')
                if kind == 'audio':
                    media.append(('audio', None))
                elif kind == 'image':
                    media.append(('image', feature(item['data'][:1].float().cpu().clamp(0, 1), max_pixels)))
                elif kind == 'video':
                    frames = item['data'].float().cpu().clamp(0, 1)
                    stamps = [float(t) for t in item.get('timestamps') or [i / 2 for i in range(len(frames))]]
                    if len(frames) % 2:
                        frames = torch.cat((frames, frames[-1:]))
                        stamps.append(stamps[-1])
                    media.append(('video', [((stamps[i] + stamps[i + 1]) / 2, feature(frames[i:i + 2], max_pixels))
                                            for i in range(0, len(frames), 2)]))
                else:
                    raise ValueError(f'Unknown H3 reference item {kind!r}.')
            return media
        return self._encode(prompt, features, media=True)


def as_text_encoder(value):
    from diffusion.values import component
    if value is None or isinstance(value, H3TextEncoder):
        return value
    encoder = component(value, 'text_encoder')
    if encoder.family != 'minimax_h3':
        raise ValueError('Connect the MiniMax H3 Qwen3-VL 32B text encoder.')
    return H3TextEncoder(encoder)


# --------------------------------------------------------------------- VAEs

@dataclass(frozen=True)
class H3VideoVAE:
    component: object
    downscale_ratio = 16

    def encode(self, pixels):
        """IMAGE [T,H,W,3] -> [1,24,latent T,H/16,W/16]."""
        from diffusion.minimax_h3.video_encoder import load_video_encoder
        x = pixels[..., :3].float().cpu().clamp(0, 1).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
        with _operation(self.component, 'h3_extender_video_encoder',
                        lambda ckpt, check: load_video_encoder(ckpt, check=check), 512 * MIB) as (model, _, check):
            return model.encode(x, check=check).cpu()

    def decode(self, latent):
        """[1,24,T,h,w] -> IMAGE [frames,H,W,3] on CPU."""
        from diffusion.minimax_h3.video_vae import load_video_decoder
        chunks = []
        with _operation(self.component, 'h3_extender_video_vae',
                        lambda ckpt, check: load_video_decoder(ckpt, check=check), 1024 * MIB) as (model, _, check):
            for chunk in model.iter_decode(latent.float(), check=check):
                check()
                chunks.append(chunk[0].detach().float().cpu().permute(1, 2, 3, 0).contiguous())
        return torch.cat(chunks)


@dataclass(frozen=True)
class H3AudioVAE:
    component: object
    audio_sample_rate = 32000
    sample_rate = 32000

    def encode(self, waveform):
        """[1, samples, channels] at 32 kHz -> [1,32,2,T]."""
        from diffusion.minimax_h3.audio_encoder import load_audio_encoder
        x = waveform.float().cpu().movedim(-1, 1)
        if x.shape[1] == 1:
            x = x.repeat(1, 2, 1)
        x = x[:, :2].clamp(-1, 1).contiguous()
        with _operation(self.component, 'h3_extender_audio_encoder',
                        lambda ckpt, check: load_audio_encoder(ckpt, check=check), 512 * MIB) as (model, device, check):
            return model.encode(x.to(device), check=check).cpu()

    def decode(self, latent):
        """[1,32,2,T] -> [1, samples, 2] at 32 kHz."""
        from diffusion.minimax_h3.audio_vae import load_audio_decoder
        with _operation(self.component, 'h3_extender_audio_vae',
                        lambda ckpt, check: load_audio_decoder(ckpt, check=check), 512 * MIB) as (model, device, check):
            return model.decode(latent.float().to(device), check=check).float().cpu().movedim(1, -1)


def as_vae(value, kind):
    from diffusion.values import component
    from diffusion.minimax_h3.backend import vae_kind
    from diffusion.minimax_h3.safetensors_io import open_h3_checkpoint
    if value is None or isinstance(value, (H3VideoVAE, H3AudioVAE)):
        return value
    vae = component(value, 'vae')
    if vae.family != 'minimax_h3':
        raise ValueError(f'Connect the MiniMax H3 {kind} VAE.')
    with open_h3_checkpoint(vae.path) as ckpt:
        found = vae_kind(set(ckpt.keys()))
    if found != kind:
        raise ValueError(f'This socket needs the H3 {kind} VAE, not the {found} VAE.')
    return H3VideoVAE(vae) if kind == 'video' else H3AudioVAE(vae)


# ----------------------------------------------------------------- sampling

def _geometry(video):
    from diffusion.minimax_h3.values import AVGeometry
    _, _, t, h, w = video.shape
    if t < 2 or (t - 2) % 5:
        raise ValueError(f'Invalid H3 video latent length {t}.')
    return AVGeometry(w * 16, h * 16, 5 + 17 * ((t - 2) // 5))


def _guides(options, seed, geometry):
    """The Extender's guides as SpaghUI H3 keyframes and media references."""
    from diffusion.minimax_h3.guides import prepare_keyframes
    from diffusion.minimax_h3.media_references import prepare_clean_media
    video_guides, audio_guides = [], []
    for kf in options.get('minimax_keyframes') or ():
        frame = float(kf.get('resolved_frame_index', 0))
        if kf.get('latent') is not None:
            video_guides.append((frame, kf['latent']))
        if kf.get('audio_latent') is not None:
            audio_guides.append((frame, kf['audio_latent']))
    items = []
    for block in options.get('minimax_refs') or ():
        kind = block.get('kind')
        if kind == 'image':
            items.append(('image', block['latent'], None))
        elif kind == 'video':
            items.append(('video', block['latent'], None))
        elif kind == 'video_audio':
            items.append(('video', block['latent'], block.get('audio_latent') if int(block.get('ref_audio_t', 0) or 0) else None))
        elif kind == 'audio':
            if int(block.get('ref_audio_t', 0) or 0) > 0:
                items.append(('audio', None, block['audio_latent']))
        else:
            raise ValueError(f'Unknown H3 reference kind {kind!r}.')
    references = prepare_clean_media(tuple(items), seed) if items else ()
    return prepare_keyframes(geometry, video_guides, audio_guides, seed), references


def sample(model, conditioning, latent, seed, steps, denoise=1.0, sigmas=None, callback=None,
           sampler='euler', scheduler='simple'):
    """Sample an H3 LATENT dict with the Extender's conditioning (CFG 1), on SpaghUI's H3 sampler.

    Returns a new LATENT dict with AVSamples on CPU.
    """
    from diffusion.minimax_h3.values import AVLatent
    from diffusion.minimax_h3.sampling import sample_av, validate_sigmas, h3_sigmas
    from studio_log import log
    from .services import AVSamples, report_progress
    model = as_model(model)
    video, audio = latent['samples'].unbind()
    video = video[:1].float().cpu()
    audio = audio[:1].float().cpu()
    geometry = _geometry(video)
    if sigmas is not None:
        schedule = validate_sigmas([float(s) for s in (sigmas.tolist() if torch.is_tensor(sigmas) else sigmas)])
    else:
        schedule = h3_sigmas(str(scheduler), max(1, int(steps)), float(denoise))
    if schedule[0] >= 1:
        init = AVLatent(geometry)
    else:
        init = AVLatent(geometry, video, audio)
    embeddings, options = conditioning[0][0], conditioning[0][1]
    if embeddings.ndim != 3 or embeddings.shape[0] != 1 or embeddings.shape[2] != 5120:
        raise ValueError('H3 needs conditioning from its Qwen3-VL 32B text encoder.')
    tags = options.get('minimax_text_tags')
    keyframes, references = _guides(options, int(seed), geometry)
    calls = 2 if sampler == 'heun' else 1
    total = (len(schedule) - 1) * calls
    with _dit(model) as (dit, device, check):
        text = dit.refine_text(embeddings[0].to(device))
        tags = tags.to(device) if tags is not None else None
        index = 0

        def step(v, a, sv, sa, _):
            nonlocal index
            check()
            index += 1
            log.info('MiniMax H3 Extender · %s step %d/%d · sigma %.4f', sampler, index, total, sv)
            result = dit(v, a, text, sv, sa, refined=True, keyframes=keyframes, media_references=references,
                         text_tags=tags, check=check)
            if not all(torch.isfinite(z).all() for z in result):
                raise ValueError('Nonfinite H3 velocity.')
            # The node's progress, step by step, as ComfyUI's sampler callback did.
            report_progress(index / total)
            if callback is not None:
                callback(index - 1, None, None, total)
            return result
        result = sample_av(init, schedule, step, sampler=str(sampler), seed=int(seed), device=device, checkpoint=check)
    if not all(torch.isfinite(z).all() for z in (result.video, result.audio)):
        raise ValueError('Nonfinite H3 sampled latent.')
    out = {key: value for key, value in latent.items() if key not in ('samples', 'noise_mask')}
    out['samples'] = AVSamples((result.video, result.audio))
    return out


def _dit(model):
    from contextlib import contextmanager

    @contextmanager
    def run():
        from diffusion.minimax_h3.backend import clear_other_models, residency
        from diffusion.minimax_h3.model import load_target_dit
        from diffusion.minimax_h3.safetensors_io import open_h3_checkpoint
        from diffusion.minimax_h3.lora import mounted_loras
        from diffusion.minimax_h3.layers import attention_backend, TOKEN_CHUNK, HEAD_CHUNK
        from studio_log import log
        component = model.component
        rt = runtime()
        try:
            with rt.operation(component, checkpoint()) as check:
                clear_other_models(rt)
                with open_h3_checkpoint(component.path) as ckpt:
                    dit = load_target_dit(ckpt, check=check)
                device = rt.memory.device
                if torch.device(device).type == 'cuda':
                    torch.cuda.empty_cache()
                log.info('MiniMax H3 Extender · Attention %s · %d heads/group · %d tokens/tile',
                         attention_backend(device), HEAD_CHUNK, TOKEN_CHUNK)
                with mounted_loras(dit, component.loras, progress=log.info, check=check), \
                        residency(rt, component, dit, 'h3_dit', 0, check):
                    yield dit, device, check
                del dit
        finally:
            release_cuda_cache()
    return run()


def sample_masked(model, conditioning, latent, noise, sigmas, video_mask, seed, callback=None):
    """Masked (inpaint) H3 sampling for Face Refine, CFG 1, Euler, on SpaghUI's masked sampler.

    Same contract as a ComfyUI KSampler with a denoise mask and the Face Refine
    model patches: the sampler blends by the video mask (the model is not told
    about it), held regions are re-noised to the current sigma, the audio is held
    clean, and the model is called with the blended input. SpaghUI draws the
    video noise from ``seed`` exactly as the Extender's noise object does.
    """
    from diffusion.minimax_h3.values import AVLatent
    from diffusion.minimax_h3.sampling import validate_sigmas, sample_euler_masked
    from studio_log import log
    from .services import AVSamples, report_progress
    model = as_model(model)
    clean_v, clean_a = (t[:1].float().cpu() for t in latent['samples'].unbind())
    schedule = validate_sigmas([float(s) for s in (sigmas.tolist() if torch.is_tensor(sigmas) else sigmas)])
    embeddings, options = conditioning[0][0], conditioning[0][1]
    tags = options.get('minimax_text_tags')
    geometry = _geometry(clean_v)
    keyframes, references = _guides(options, int(seed), geometry)
    if video_mask is None:
        mask = torch.ones((1, 1, *clean_v.shape[2:]))
    else:
        # The Extender's mask repeats one plane over the 24 latent channels.
        mask = video_mask[:1, :1].float().cpu().clamp(0, 1)
        mask = mask.expand(1, 1, *clean_v.shape[2:]).contiguous()
    total = len(schedule) - 1
    with _dit(model) as (dit, device, check):
        text = dit.refine_text(embeddings[0].to(device))
        tags = tags.to(device) if tags is not None else None
        index = 0

        def step(blended, held_audio, sv, sa, _):
            nonlocal index
            check()
            index += 1
            log.info('MiniMax H3 Face Refine · Step %d/%d · sigma %.4f', index, total, sv)
            result = dit(blended, held_audio, text, sv, sa, refined=True, keyframes=keyframes,
                         media_references=references, text_tags=tags, audio_held=True, check=check)
            if not torch.isfinite(result[0]).all():
                raise ValueError('Nonfinite H3 Face Refine velocity.')
            report_progress(index / total)
            if callback is not None:
                callback(index - 1, None, None, total)
            return result
        result = sample_euler_masked(AVLatent(geometry, clean_v, clean_a, mask), schedule, step,
                                     seed=int(seed), device=device, checkpoint=check)
    if not torch.isfinite(result.video).all():
        raise ValueError('Nonfinite H3 Face Refine latent.')
    out = {key: value for key, value in latent.items() if key not in ('samples', 'noise_mask')}
    out['samples'] = AVSamples((result.video, clean_a))
    return out
