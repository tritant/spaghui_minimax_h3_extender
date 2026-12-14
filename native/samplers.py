"""The sampler calls Face Refine makes, on SpaghUI's H3 sampler (masked Euler, CFG 1, all H3 schedules)."""
import torch

from .models import sample_masked
from .services import AVSamples

from diffusion.minimax_h3.sampling import SCHEDULERS

# Face Refine samples with a denoise mask: SpaghUI's masked H3 sampler is Euler.
SAMPLER_NAMES = ['euler']
SCHEDULER_NAMES = list(SCHEDULERS)


class KSampler:
    SAMPLERS = SAMPLER_NAMES
    SCHEDULERS = SCHEDULER_NAMES


def sampler_object(name):
    if name != 'euler':
        raise ValueError('SpaghUI\'s MiniMax H3 sampler supports Euler only.')
    return name


def calculate_sigmas(model_sampling, scheduler, steps):
    from diffusion.minimax_h3.sampling import h3_sigmas
    return torch.tensor(h3_sigmas(str(scheduler), int(steps)), dtype=torch.float32)


def prepare_noise(samples, seed, batch_inds=None):
    """Seeded noise for both H3 streams, in SpaghUI's order (video, then audio)."""
    generator = torch.Generator(device='cpu').manual_seed(int(seed))
    return AVSamples(tuple(torch.randn(t[:1].shape, generator=generator, dtype=torch.float32) for t in samples.unbind()))


def fix_empty_latent_channels(model, samples, *args, **kwargs):
    return samples


class CFGGuider:
    def __init__(self, model):
        self.model_patcher = model
        self.conditioning = None

    def inner_set_conds(self, conds):
        self.conditioning = conds['positive']

    def sample(self, noise, latent_image, sampler, sigmas, denoise_mask=None, callback=None,
               disable_pbar=False, seed=0):
        mask = denoise_mask.unbind()[0] if denoise_mask is not None else None
        result = sample_masked(self.model_patcher, self.conditioning, {'samples': latent_image}, noise, sigmas,
                               mask, seed, callback=callback)
        return result['samples']
