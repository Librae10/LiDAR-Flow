import dataclasses
import datetime
import json
import os
import warnings
from pathlib import Path

import accelerate
import copy
import datasets as ds
import natten
import torch
import torch.nn.functional as F
from ema_pytorch import EMA
from rich import print
from simple_parsing import ArgumentParser
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

import r2flow.utils
from APD_utils.flow_match_euler_piece_0to1 import FlowMatchEulerDiscreteScheduler
from APD_utils.ReFlow_sample import ReFlow_Solver
natten.use_fused_na(mode=True, kv_parallel=True)

warnings.filterwarnings("ignore", category=UserWarning)


def parse_distilled_boundaries(values: list[float]) -> list[float]:
    if len(values) < 2:
        raise ValueError("--distilled_boundaries requires at least 2 values.")
    for i in range(1, len(values)):
        if values[i] <= values[i - 1]:
            raise ValueError("--distilled_boundaries must be strictly increasing.")
    return values


def uniform_window_ids(num_windows: int) -> list[float]:
    return [i / num_windows for i in range(num_windows + 1)]


def main(cfg: r2flow.utils.option.DefaultConfig, args):
    torch._dynamo.config.automatic_dynamic_shapes = False
    torch._dynamo.config.suppress_errors = True
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.enabled = True

    distilled_boundaries = parse_distilled_boundaries(args.distilled_boundaries)
    num_windows = len(distilled_boundaries) - 1
    window_ids = uniform_window_ids(num_windows)

    teacher_model, lidar_utils, _ = r2flow.utils.inference.setup_model(args.init_ckpt)
    # =================================================================================
    # Accelerator
    # =================================================================================

    project_dir = Path(cfg.training.output_dir) / cfg.data.dataset / cfg.data.projection

    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=cfg.training.gradient_accumulation_steps,
        mixed_precision=cfg.training.mixed_precision,
        log_with=["tensorboard"],
        project_dir=project_dir,
        dynamo_backend=cfg.training.dynamo_backend,
        dataloader_config=accelerate.DataLoaderConfiguration(
            split_batches=True,
        ),
        step_scheduler_with_optimizer=True,
    )
    if accelerator.is_main_process:
        print(cfg)
        print(f"Distilled boundaries: {distilled_boundaries}")
        print(f"Number of processes (GPUs): {accelerator.num_processes}")
        os.makedirs(project_dir, exist_ok=True)
        project_name = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
        accelerator.init_trackers(project_name=project_name)
        tracker = accelerator.get_tracker("tensorboard")
        path = Path(tracker.logging_dir) / "training_config.json"
        training_config = dataclasses.asdict(cfg)
        training_config["distill"] = {
            "init_ckpt": args.init_ckpt,
            "num_windows": num_windows,
            "num_steps": args.num_steps,
            "num_timesteps": args.num_timesteps,
            "window_ids": window_ids,
            "distilled_boundaries": distilled_boundaries,
        }
        json.dump(training_config, open(path, "w"), indent=4)
    device = accelerator.device
    accelerate.utils.set_seed(cfg.training.seed, device_specific=True)

    num_steps_training = cfg.training.num_images_training // cfg.training.batch_size
    num_steps_lr_warmup = cfg.training.num_images_lr_warmup // cfg.training.batch_size

    # =================================================================================
    # Models
    # =================================================================================

    model = copy.deepcopy(teacher_model)
    if "spherical" in cfg.data.projection:
        # Spherical projection
        model.coords = r2flow.utils.lidar.get_hdl64e_linear_ray_angles(
            *cfg.data.resolution
        )
    elif "unfolding" in cfg.data.projection:
        # Scan unfolding
        model.coords = F.interpolate(
            torch.load(f"data/{cfg.data.dataset}/unfolding_angles.pth"),
            size=cfg.data.resolution,
            mode="nearest-exact",
        )
    else:
        raise ValueError(f"Unknown: {cfg.data.projection}")

    if accelerator.is_main_process:
        print(
            f"Number of model parameters: {r2flow.utils.inference.count_parameters(model):,}"
        )

    if accelerator.is_main_process:
        ema = EMA(
            model,
            beta=cfg.training.ema_decay,
            update_every=cfg.training.ema_update_every,
            update_after_step=num_steps_lr_warmup
            * cfg.training.gradient_accumulation_steps,
        )
        ema.to(device)


    timestep_sampler = r2flow.utils.timestep_sampler.TimestepSampler(
        distribution=cfg.training.timestep_distribution,
    )

    if cfg.training.loss_fn == "l2":
        # Rectified Flow [Liu et al. ICLR 2023]
        loss_fn = F.mse_loss
    elif cfg.training.loss_fn == "l1":
        loss_fn = F.l1_loss
    elif cfg.training.loss_fn == "smooth_l1":
        loss_fn = F.smooth_l1_loss
    elif cfg.training.loss_fn == "pseudo_huber":
        # 2-Rectified Flow++ [Lee et al. NeurIPS 2024]
        loss_fn = r2flow.utils.training.pseudo_huber_loss
    else:
        raise ValueError(f"Unknown: {cfg.training.loss_fn}")

    # =================================================================================
    # Optimizer & dataloader
    # =================================================================================

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.training.lr,
        betas=(cfg.training.adam_beta1, cfg.training.adam_beta2),
        weight_decay=cfg.training.adam_weight_decay,
        eps=cfg.training.adam_epsilon,
    )


    dataset = ds.load_dataset(
        path=f"r2flow/data/{cfg.data.dataset}",
        name=cfg.data.projection,
        split=ds.Split.TRAIN,
        num_proc=cfg.training.num_workers,
        trust_remote_code=True,
    ).with_format("torch")

    if accelerator.is_main_process:
        print(dataset)

    dataloader = DataLoader(
        dataset,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=cfg.training.num_workers,
        drop_last=True,
        pin_memory=True,
    )

    lr_scheduler = r2flow.utils.training.get_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=num_steps_lr_warmup * cfg.training.gradient_accumulation_steps,
        num_training_steps=num_steps_training
        * cfg.training.gradient_accumulation_steps,
    )

    scheduler_Reflow = FlowMatchEulerDiscreteScheduler(
        num_train_timesteps=args.num_timesteps,
        shift=1.0,
        num_time_windows=num_windows,
        window_ids=window_ids,
    )

    teacher_Solver = ReFlow_Solver(scheduler_Reflow)

    teacher_model.eval()
    model, teacher_model, scheduler_Reflow, teacher_Solver, lidar_utils, optimizer, dataloader, lr_scheduler = accelerator.prepare(
        model, teacher_model, scheduler_Reflow, teacher_Solver, lidar_utils, optimizer, dataloader, lr_scheduler
    )

    # =================================================================================
    # Utilities
    # =================================================================================

    def preprocess(batch):
        x = []
        if cfg.data.data_format == "cartesian":
            mask = lidar_utils.get_mask(batch["depth"])
            x += [batch["xyz"] / lidar_utils.max_depth * mask]
        else:
            x += [lidar_utils.convert_metric_depth(batch["depth"])]
        if cfg.data.train_reflectance:
            x += [lidar_utils.normalize(batch["reflectance"])]
        x = torch.cat(x, dim=1)
        x = F.interpolate(x.to(device), size=cfg.data.resolution, mode="nearest-exact")
        return x


    # =================================================================================
    # Main loop
    # =================================================================================

    progress_bar = tqdm(
        range(num_steps_training),
        desc="training",
        dynamic_ncols=True,
        disable=not accelerator.is_main_process,
    )

    global_step = 0
    while global_step < num_steps_training:
        model.train()
        for batch in dataloader:
            # =================================================================================
            # Training
            # =================================================================================

            x_1 = preprocess(batch)  # clean image
            x_0 = torch.randn_like(x_1)  # noise image, from 0 to 1


            t = timestep_sampler(x_1.shape[0], device=device)

            t_start, t_end = scheduler_Reflow.time_windows.lookup_window(t)

            # Map window_ids[i] -> window_ids_target[i] for all i.
            # Write to a temp tensor to avoid double-mapping when target values overlap with source values.
            t_start_mapped = t_start.clone()
            t_end_mapped = t_end.clone()
            for i in range(len(window_ids)):
                t_start_mapped[t_start == window_ids[i]] = distilled_boundaries[i]
                t_end_mapped[t_end == window_ids[i]] = distilled_boundaries[i]
            t_start = t_start_mapped
            t_end = t_end_mapped

            t_start = t_start.to(device=device, dtype=torch.float32)
            t_end = t_end.to(device=device, dtype=torch.float32)

            t = t_start.clone()
            x_t = t[:, None, None, None] * x_1 + (1 - t[:, None, None, None]) * x_0 # from noise to clean, from 0 to 1

            with torch.no_grad():
                with torch.cuda.amp.autocast():
                    x_t_end = teacher_Solver.solve(
                        latents=x_t,
                        unet=teacher_model,
                        t_start=t_start,
                        t_end=t_end,
                        num_steps=args.num_steps,
                    )
                x_t_end = x_t_end.float()
                dt = (t_end - t_start)
                u_t = (x_t_end - x_t) / dt[:, None, None, None]

            with accelerator.accumulate(model):

                v_t = model(t=t, x=x_t)
                loss = loss_fn(v_t, u_t)

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            # =================================================================================
            # Logging
            # =================================================================================

            global_step += 1
            num_images = global_step * cfg.training.batch_size
            log = {f"training/loss/{cfg.training.loss_fn}": loss.item()}
            for j, group in enumerate(optimizer.param_groups):
                log[f"training/lr/{j}"] = group["lr"]

            if accelerator.is_main_process:
                ema.update()
                log["training/ema/decay"] = ema.get_current_decay()

                if global_step % cfg.training.num_steps_checkpoint == 0:
                    save_dir = Path(tracker.logging_dir) / "models"
                    save_dir.mkdir(exist_ok=True, parents=True)
                    checkpoint_cfg = dataclasses.asdict(cfg)
                    checkpoint_cfg["distill"] = {
                        "init_ckpt": args.init_ckpt,
                        "num_windows": num_windows,
                        "num_steps": args.num_steps,
                        "num_timesteps": args.num_timesteps,
                        "window_ids": window_ids,
                        "distilled_boundaries": distilled_boundaries,
                    }
                    torch.save(
                        {
                            "cfg": checkpoint_cfg,
                            "weights": ema.ema_model.state_dict(),
                            "weights_curr": model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "lr_scheduler": lr_scheduler.state_dict(),
                            "num_images": num_images,
                        },
                        save_dir / f"checkpoint_{num_images:010d}.pth",
                    )

            accelerator.log(log, step=num_images)
            progress_bar.update(1)
            if global_step >= num_steps_training:
                break 

    accelerator.end_training()



if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_arguments(r2flow.utils.option.DefaultConfig, dest="cfg")
    parser.add_argument(
        "--init_ckpt",
        type=str,
        default="trained_model/r2flow-kitti360-1rf.pth",
        help="Path to the teacher model checkpoint.",
    )
    parser.add_argument("--num_steps", type=int, default=20)
    parser.add_argument("--num_timesteps", type=int, default=1000)
    parser.add_argument(
        "--distilled_boundaries",
        type=float,
        nargs="+",
        default=[0.0, 0.14, 0.42, 0.78, 1.0],
        help="Adaptive distilled time boundaries from t=0 to t=1, e.g. --distilled_boundaries 0 0.14 0.42 0.78 1",
    )
    args = parser.parse_args()
    main(args.cfg, args)