import os
import warnings
from argparse import ArgumentParser

import accelerate
import torch
from rich import print
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

import r2flow.utils
from APD_utils.dp_seg_utils import dp_segment_optimal

warnings.filterwarnings("ignore", category=UserWarning)

os.environ["TORCHDYNAMO_DISABLE"] = "1"

BATCH_SIZE = 1


def sample(args):
    torch.set_grad_enabled(False)
    torch._dynamo.config.automatic_dynamic_shapes = False
    torch._dynamo.config.suppress_errors = True
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.enabled = True

    model, _, cfg = r2flow.utils.inference.setup_model(args.ckpt)
    shape = (model.in_channels, *cfg.data.resolution)

    accelerator = accelerate.Accelerator(
        mixed_precision=cfg.training.mixed_precision,
        dynamo_backend=cfg.training.dynamo_backend,
        dataloader_config=accelerate.DataLoaderConfiguration(
            split_batches=True,
            even_batches=False,
        ),
        step_scheduler_with_optimizer=True,
    )
    device = accelerator.device
    accelerate.utils.set_seed(cfg.training.seed, device_specific=True)

    if accelerator.is_main_process:
        print(cfg)

    seeds = torch.arange(args.num_samples, dtype=torch.long)
    if accelerator.is_main_process:
        print(f"#seeds: {len(seeds):,}")

    dataloader = DataLoader(
        TensorDataset(seeds),
        batch_size=BATCH_SIZE,
        num_workers=0,
        drop_last=False,
    )

    model, dataloader = accelerator.prepare(model, dataloader)

    def sample_z_0(seed):
        seed = int(seed.reshape(-1)[0].item())
        rng = torch.Generator(device=device).manual_seed(seed)
        return torch.randn(*shape, device=device, generator=rng)

    def update(model_output, sample, sigmas, step_index):
        sample = sample.to(torch.float32)
        sigma = sigmas[step_index]
        sigma_next = sigmas[step_index + 1]
        sigma_diff = (sigma_next - sigma).reshape(1, 1, 1, 1)
        prev_sample = sample + sigma_diff * model_output
        return prev_sample.to(model_output.dtype)

    progress = tqdm(
        dataloader,
        desc="Generating...",
        dynamic_ncols=True,
        disable=not accelerator.is_local_main_process,
    )

    all_pred_list = []
    t = torch.linspace(0, 1, args.num_steps + 1, device=device)

    for (seed,) in progress:
        z_0 = sample_z_0(seed).unsqueeze(0)
        latents = z_0
        v_pred_list = []

        with torch.no_grad():
            for i in range(len(t) - 1):
                timestep = t[i].reshape(1)
                v_pred = model(t=timestep, x=latents)
                latents = update(v_pred, latents, t, i)
                v_pred_list.append(v_pred.squeeze(0).float())

        all_pred_list.append(torch.stack(v_pred_list).half())

    T = all_pred_list[0].shape[0]
    all_pred_list = [x.reshape(T, -1) for x in all_pred_list]

    seg_list, total_error = dp_segment_optimal(
        all_pred_list, num_segments=args.num_segments, weighted="huber"
    )
    print("huber", seg_list, total_error)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="trained_model/r2flow-kitti360-1rf.pth")
    parser.add_argument("--num_samples", type=int, default=256)
    parser.add_argument(
        "--num_steps",
        type=int,
        default=100,
        help="Number of Euler steps from t=0 to t=1 for trajectory recording.",
    )
    parser.add_argument(
        "--num_segments",
        type=int,
        default=4,
        help="Number of piecewise segments for adaptive timestep selection.",
    )
    args = parser.parse_args()
    sample(args)
