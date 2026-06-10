"""SAMPLING ONLY."""

import torch
import numpy as np
from tqdm import tqdm
from functools import partial

import copy

# Copied from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion.retrieve_timesteps
def retrieve_timesteps(
    scheduler,
    num_inference_steps = None,
    device = None,
    timesteps = None,
    sigmas = None,
    **kwargs,
):
    r"""
    Calls the scheduler's `set_timesteps` method and retrieves timesteps from the scheduler after the call. Handles
    custom timesteps. Any kwargs will be supplied to `scheduler.set_timesteps`.

    Args:
        scheduler (`SchedulerMixin`):
            The scheduler to get timesteps from.
        num_inference_steps (`int`):
            The number of diffusion steps used when generating samples with a pre-trained model. If used, `timesteps`
            must be `None`.
        device (`str` or `torch.device`, *optional*):
            The device to which the timesteps should be moved to. If `None`, the timesteps are not moved.
        timesteps (`List[int]`, *optional*):
            Custom timesteps used to override the timestep spacing strategy of the scheduler. If `timesteps` is passed,
            `num_inference_steps` and `sigmas` must be `None`.
        sigmas (`List[float]`, *optional*):
            Custom sigmas used to override the timestep spacing strategy of the scheduler. If `sigmas` is passed,
            `num_inference_steps` and `timesteps` must be `None`.

    Returns:
        `Tuple[torch.Tensor, int]`: A tuple where the first element is the timestep schedule from the scheduler and the
        second element is the number of inference steps.
    """
    if timesteps is not None and sigmas is not None:
        raise ValueError("Only one of `timesteps` or `sigmas` can be passed. Please choose one to set custom values")
    if timesteps is not None:
        accepts_timesteps = "timesteps" in set(inspect.signature(scheduler.set_timesteps).parameters.keys())
        if not accepts_timesteps:
            raise ValueError(
                f"The current scheduler class {scheduler.__class__}'s `set_timesteps` does not support custom"
                f" timestep schedules. Please check whether you are using the correct scheduler."
            )
        scheduler.set_timesteps(timesteps=timesteps, device=device, **kwargs)
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    elif sigmas is not None:
        accept_sigmas = "sigmas" in set(inspect.signature(scheduler.set_timesteps).parameters.keys())
        if not accept_sigmas:
            raise ValueError(
                f"The current scheduler class {scheduler.__class__}'s `set_timesteps` does not support custom"
                f" sigmas schedules. Please check whether you are using the correct scheduler."
            )
        scheduler.set_timesteps(sigmas=sigmas, device=device, **kwargs)
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    else:
        scheduler.set_timesteps(num_inference_steps, device=device, **kwargs)
        timesteps = scheduler.timesteps
    return timesteps, num_inference_steps

class ReFlow_Solver():
    def __init__(self, scheduler) -> None:
        self.scheduler_copy = copy.deepcopy(scheduler)

    def solve(self,
              latents,
              unet,
              t_start,
              t_end,
              num_steps=2,
              sigmas=None,
              ):

        if sigmas is None:
            window_start = t_start.cpu().numpy()
            window_end = t_end.cpu().numpy()
            sigmas = np.linspace(window_start, window_end, num_steps+1, endpoint=True).transpose(1, 0)

            sigmas = torch.from_numpy(sigmas).to(dtype=torch.float32, device=latents.device)
        timestep_list = sigmas[:, :-1]

        for i in range(num_steps):
            timestep = timestep_list[:, i]
            noise_pred = unet(t=timestep, x=latents)

            # generate next latents
            latents = self.update(noise_pred, latents, sigmas, i)

        return latents

    def update(self, model_output, sample, sigmas, step_index):
        sample = sample.to(torch.float32)
        sigma = sigmas[:, step_index]
        sigma_next = sigmas[:, (step_index + 1)]
        sigma_diff = (sigma_next - sigma).reshape(sigmas.shape[0], 1, 1, 1)
        prev_sample = sample + sigma_diff * model_output
        prev_sample = prev_sample.to(model_output.dtype)

        return prev_sample