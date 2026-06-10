# LiDAR-Flow

PyTorch implementation of **[Adaptive Piecewise Distillation for Efficient LiDAR Data Generation](https://ojs.aaai.org/index.php/AAAI/article/view/37563/41525)** (AAAI 2026, oral presentation). This repository applies adaptive piecewise distillation on top of [R2Flow](https://github.com/kazuto1011/r2flow).

Much of this codebase is built upon [R2Flow](https://github.com/kazuto1011/r2flow). We thank the R2Flow authors for their open-source release.

**Questions or issues?** Contact Ruibo Li at [ruibo001@e.ntu.edu.sg](mailto:ruibo001@e.ntu.edu.sg).

---

## Setup

Environment and data preparation follow the [R2Flow setup guide](https://github.com/kazuto1011/r2flow#setup):

- **[Dataset](https://github.com/kazuto1011/r2flow#dataset-optional)** — KITTI-360 download and `KITTI360_ROOT` (required for training and evaluation)
- **[Dependencies](https://github.com/kazuto1011/r2flow#dependencies)** — Python environment; also install `diffusers`

---

## Evaluation

Evaluation is a two-step pipeline: generate LiDAR samples with the distilled model, then compare them against the KITTI-360 test set. Before running step 2, set each `data_dir` in `[r2flow/data/kitti_360/kitti_360.py](r2flow/data/kitti_360/kitti_360.py)` to your local KITTI-360 `data_3d_raw` path.

**Checkpoint.** Download the [pretrained distilled model](https://drive.google.com/file/d/1rAXFWAjqEtmhjG_tgJkR77nISihMXJAO/view?usp=sharing) and place it at `trained_model/distilled-r2flow.pth`, or pass your own path via `--ckpt`.

### 1. Sample with the distilled generator

`sample-distill.py` runs piecewise flow integration. `--timesteps` is the schedule from t=0 to t=1.

```
python sample-distill.py \
    --timesteps 0.0 0.14 0.42 0.78 1.0 \
    --ckpt trained_model/distilled-r2flow.pth \
    --output_dir output/distilled-r2flow 
```

### 2. Compute metrics

`evaluate.py` extracts features from real KITTI-360 data and your generated samples, then reports metrics. 

```
python evaluate.py \
    --sample_dir output/distilled-r2flow \
    --export_name output/distilled-r2flow-results 
```

Results are printed to the terminal and saved to `output/distilled-r2flow-results.json`. Metrics include **FRD**, **FRID**, **FPD**, **FSVD**, **FPVD** (Fréchet distance + squared MMD each), and **BEV-JSD** / **BEV-MMD**. 

---

## Training

### 1. **Adaptive timestep selection**

Download the [1-RF model](https://github.com/kazuto1011/r2flow/releases/download/weights/r2flow-kitti360-1rf.pth) from R2Flow as the teacher model, and place it under `trained_model/`. Then run `timestep_select.py` to perform **Adaptive timestep selection** for 1-RF.

```
python timestep_select.py --num_segments 4 --ckpt trained_model/r2flow-kitti360-1rf.pth
```

### 2. Adaptive piecewise distillation

Run `train-distill.py` to distil the 1-RF teacher into a piecewise student model. Pass the boundaries from step 1 via `--distilled_boundaries`.

`timestep_select.py` prints segmentation cut points as integer indices (`seg_list`, from `0` to `T`, with `T=100` by default). Convert them to flow-time boundaries in `[0, 1]` by dividing each index by `T`. For example, `[0, 14, 42, 78, 100]` becomes `0.0 0.14 0.42 0.78 1.0`.

```
CUDA_VISIBLE_DEVICES=0,1 accelerate launch \
    --multi_gpu \
    --num_processes 2 \
    train-distill.py \
    --init_ckpt trained_model/r2flow-kitti360-1rf.pth \
    --distilled_boundaries 0.0 0.14 0.42 0.78 1.0
```

Optional distillation arguments:

- `--num_steps` — ODE solver steps per segment during distillation (default: `20`)

## Citation

If you find this code useful, please cite our paper:

```bibtex
@inproceedings{li2026adaptive,
  title={Adaptive Piecewise Distillation for Efficient LiDAR Data Generation},
  author={Li, Ruibo and Yang, Xiaofeng and Yang, Ze and Wei, Jiacheng and Miao, Chunyan and Lin, Guosheng},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={40},
  number={8},
  pages={6360--6368},
  year={2026}
}
```

## Acknowledgements

- [R2Flow](https://github.com/kazuto1011/r2flow)
- [PeRFlow](https://github.com/magic-research/piecewise-rectified-flow)
- [torchcfm](https://github.com/atong01/conditional-flow-matching)
- [lidargen](https://github.com/vzyrianov/lidargen)
- [LiDAR-Diffusion](https://github.com/hancyran/LiDAR-Diffusion)

