# Single-Camera (Front-Only) Multiview Post-Training and Inference

This guide walks through the complete workflow for using the Cosmos-Transfer2.5 multiview
model with a single front-wide camera, including inference with the pre-trained checkpoint,
fine-tuning on your own data, and inference with the fine-tuned model.

## Table of Contents

- [Overview](#overview)
- [Step 1: Inference with Pre-trained Checkpoint (HuggingFace)](#step-1-inference-with-pre-trained-checkpoint-huggingface)
- [Step 2: Fine-tune on Cosmos-Drive-Dreams (or Custom Dataset)](#step-2-fine-tune-on-cosmos-drive-dreams-or-custom-dataset)
  - [2a: Prepare Dataset from Cosmos-Drive-Dreams](#2a-prepare-dataset-from-cosmos-drive-dreams)
  - [2b: Using a Custom Dataset](#2b-using-a-custom-dataset)
  - [2c: Launch Training](#2c-launch-training)
  - [2d: Convert Checkpoint for Inference](#2d-convert-checkpoint-for-inference)
- [Step 3: Inference with Fine-tuned Checkpoint](#step-3-inference-with-fine-tuned-checkpoint)
- [Configuration Reference](#configuration-reference)
- [FAQ](#faq)

## Overview

The multiview model (`MultiViewControlDiT`) natively supports variable numbers of views.
By providing only the `front_wide` camera data in the inference spec (or training config),
it dynamically handles 1-view generation without any architecture changes.

Key files:
- Inference spec: `assets/multiview_example/multiview_front_only_spec.json`
- Experiment config: `cosmos_transfer2/experiments/multiview_frontonly/cosmos_multiview_frontonly_example.py`
- Dataloader config: `cosmos_transfer2/_src/transfer2_multiview/configs/vid2vid_transfer/defaults/dataloader_local.py`
- Data prep script: `scripts/prepare_front_only_dataset.py`

## Step 1: Inference with Pre-trained Checkpoint (HuggingFace)

Run inference with only the front-wide camera using the existing multiview example data.
The pre-trained checkpoint is auto-downloaded from HuggingFace on first run.

```bash
export NUM_GPUS=8
torchrun --nproc_per_node=$NUM_GPUS --master_port=12341 \
    -m examples.multiview \
    -i assets/multiview_example/multiview_front_only_spec.json \
    -o outputs/front_only_pretrained
```

The spec file only includes the `front_wide` view:
```json
{
    "name": "auto_multiview_front_only",
    "prompt_path": "prompt.txt",
    "fps": 10,
    "front_wide":{
        "input_path": "input_videos/night_front_wide_120fov.mp4",
        "control_path": "world_scenario_videos/ws_front_wide_120fov.mp4"
    }
}
```

The model automatically detects which views have a `control_path` and generates only those.

## Step 2: Fine-tune on Cosmos-Drive-Dreams (or Custom Dataset)

### 2a: Prepare Dataset from Cosmos-Drive-Dreams

The [Cosmos-Drive-Dreams](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicle-Cosmos-Drive-Dreams) HuggingFace dataset provides pre-generated synthetic RGB videos paired with HD Map controls and captions in `cosmos_synthetic/single_view/`. Each clip has 2 chunks (121 frames each) in 7 weather variants (Foggy, Golden_hour, Morning, Night, Rainy, Snowy, Sunny).

**Recommended: Partial download (~50 GB for 2000 clips)**

You do NOT need to download the full 714 GB dataset. The script supports partial downloads
and streaming extraction:

```bash
# One-command: auto-downloads only what's needed (~50 GB) and prepares 2000 clips:
python scripts/prepare_front_only_dataset.py \
    --from-synthetic assets/rdshq-data/cosmos_synthetic/single_view \
    --output_dir datasets/front_only_hdmap \
    --num_clips 2000 \
    --download
```

Or download manually for more control:
```bash
pip install huggingface_hub[cli]  # if not installed

# Download only the minimal files (~50 GB total):
huggingface-cli download nvidia/PhysicalAI-Autonomous-Vehicle-Cosmos-Drive-Dreams \
    cosmos_synthetic/single_view/caption.tar.gz --repo-type dataset --local-dir assets/rdshq-data
huggingface-cli download nvidia/PhysicalAI-Autonomous-Vehicle-Cosmos-Drive-Dreams \
    cosmos_synthetic/single_view/hdmap.tar.gz --repo-type dataset --local-dir assets/rdshq-data
huggingface-cli download nvidia/PhysicalAI-Autonomous-Vehicle-Cosmos-Drive-Dreams \
    cosmos_synthetic/single_view/generation.tar.gz.part-000 --repo-type dataset --local-dir assets/rdshq-data

# Then prepare clips:
python scripts/prepare_front_only_dataset.py \
    --from-synthetic assets/rdshq-data/cosmos_synthetic/single_view \
    --output_dir datasets/front_only_hdmap \
    --num_clips 2000
```

Download size estimates:
| Target clips | Parts needed | Download size |
|---|---|---|
| 2,000 | 1 generation part + hdmap + caption | ~50 GB |
| 5,000 | 2 generation parts + hdmap + caption | ~93 GB |
| 10,000 | 3 generation parts + hdmap + caption | ~136 GB |
| All 81,802 | all 17 parts + hdmap + caption | ~714 GB |

**Weather filtering:**
```bash
# Filter to specific weather conditions:
python scripts/prepare_front_only_dataset.py \
    --from-synthetic assets/rdshq-data/cosmos_synthetic/single_view \
    --output_dir datasets/front_only_hdmap \
    --num_clips 2000 \
    --weather Night,Rainy,Sunny
```

**Re-rendering controls in reference style (recommended):**

The pre-rendered HD Maps in `hdmap.tar.gz` use a simplified wireframe style that differs
from the gradient-shaded 3D cuboid style the pre-trained model was trained on. For best
fine-tuning quality, re-render the controls from RDS-HQ annotations:

```bash
# First, download RDS-HQ annotations (~15 GB) if you don't already have them:
wget -P scripts https://raw.githubusercontent.com/nv-tlabs/Cosmos-Drive-Dreams/main/scripts/download.py
python scripts/download.py --odir assets/rdshq-data --file_types hdmap --workers 4

# Then prepare with re-rendered controls:
python scripts/prepare_front_only_dataset.py \
    --from-synthetic assets/rdshq-data/cosmos_synthetic/single_view \
    --output_dir datasets/front_only_hdmap \
    --num_clips 2000 \
    --rerender-controls --rdshq-dir assets/rdshq-data \
    --download
```

This uses `scripts/generate_control_videos.py` to render each clip's HD Map with:
- v3 color scheme: gradient-shaded 3D cuboids (dark front → light rear, indicating direction)
- Full map elements: lanes, road boundaries, crosswalks, traffic lights
- OpenGL rendering via `moderngl` (requires GPU or headless EGL — works on DGX Spark)

> **Note**: When using `--rerender-controls --download`, the script skips downloading
> `hdmap.tar.gz` (~7 GB), saving bandwidth since controls are rendered from annotations.

**Alternative: Full download** (if you have the disk space):
```bash
wget https://raw.githubusercontent.com/nv-tlabs/Cosmos-Drive-Dreams/main/scripts/download.py
python download.py --odir assets/rdshq-data --file_types synthetic --workers 4
```

If you only need HD Map control videos (e.g., you have RGB from another source):
```bash
# Download annotations only:
python download.py --odir assets/rdshq-data --file_types hdmap --workers 4

# Generate control videos from annotations:
python scripts/prepare_front_only_dataset.py \
    --from-rdshq assets/rdshq-data \
    --output_dir datasets/front_only_hdmap \
    --num_clips 500
```

The script produces this structure:
```
datasets/front_only_hdmap/
├── videos/
│   └── ftheta_camera_front_wide_120fov/
│       ├── clip_001.mp4
│       └── ...
├── captions/
│   └── ftheta_camera_front_wide_120fov/
│       ├── clip_001.json
│       └── ...
└── control_input_hdmap_bbox/
    └── ftheta_camera_front_wide_120fov/
        ├── clip_001.mp4
        └── ...
```

### 2b: Using a Custom Dataset

To use your own data instead of Cosmos-Drive-Dreams, organize it in the same structure:

```
your_dataset/
├── videos/
│   └── ftheta_camera_front_wide_120fov/
│       └── *.mp4          (720p, ≥3s at 10fps)
├── captions/
│   └── ftheta_camera_front_wide_120fov/
│       └── *.json         ({"caption": "description..."})
└── control_input_hdmap_bbox/
    └── ftheta_camera_front_wide_120fov/
        └── *.mp4          (HD Map renderings, same resolution/duration)
```

Requirements:
- Filenames must match across `videos/`, `captions/`, and `control_input_hdmap_bbox/`
- Videos should be 720p (1280x720), ≥29 frames at 10fps
- Control inputs are HD Map renderings (use `scripts/generate_control_videos.py`)
- Captions are JSON with a `"caption"` field

Then pass your dataset path at training time:
```bash
dataloader_train.dataset.dataset_dir=your_dataset/
```

### 2c: Launch Training

```bash
export IMAGINAIRE_OUTPUT_ROOT=/path/to/outputs

torchrun --nproc_per_node=8 --master_port=12345 -m scripts.train \
    --config=cosmos_transfer2/_src/transfer2_multiview/configs/vid2vid_transfer/config.py \
    -- experiment=transfer2_auto_multiview_front_only_post_train \
    dataloader_train.dataset.dataset_dir=datasets/front_only_hdmap \
    trainer.max_iter=2000 \
    checkpoint.save_iter=500 \
    job.wandb_mode=disabled
```

Key training parameters:
- `trainer.max_iter=2000`: Total training steps (adjust based on dataset size)
- `checkpoint.save_iter=500`: Save checkpoints every N steps
- `model.config.train_sample_views_range=[1,1]`: Already set in the experiment (forces 1-view training)
- `model_parallel.context_parallel_size`: Defaults to WORLD_SIZE (num GPUs)

Checkpoints are saved to:
```
${IMAGINAIRE_OUTPUT_ROOT}/cosmos_transfer_v2p5/auto_multiview_front_only/transfer2_auto_multiview_front_only_post_train_<timestamp>/checkpoints/
```

### 2d: Convert Checkpoint for Inference

Training saves DCP checkpoints. Convert to PyTorch format for inference:

```bash
CHECKPOINTS_DIR=${IMAGINAIRE_OUTPUT_ROOT}/cosmos_transfer_v2p5/auto_multiview_front_only/transfer2_auto_multiview_front_only_post_train_*/checkpoints
CHECKPOINT_ITER=$(cat $CHECKPOINTS_DIR/latest_checkpoint.txt)
CHECKPOINT_DIR=$CHECKPOINTS_DIR/$CHECKPOINT_ITER

python scripts/convert_distcp_to_pt.py $CHECKPOINT_DIR/model $CHECKPOINT_DIR
```

This creates:
- `model_ema_bf16.pt` -- **Use this for inference**
- `model_ema_fp32.pt`
- `model.pt`

## Step 3: Inference with Fine-tuned Checkpoint

```bash
export NUM_GPUS=8
torchrun --nproc_per_node=$NUM_GPUS --master_port=12341 \
    -m examples.multiview \
    -i assets/multiview_example/multiview_front_only_spec.json \
    -o outputs/front_only_finetuned \
    --checkpoint_path $CHECKPOINT_DIR/model_ema_bf16.pt \
    --experiment transfer2_auto_multiview_front_only_post_train
```

You can also use your own input/control videos by creating a custom spec JSON:
```json
{
    "name": "my_front_only_inference",
    "prompt": "A daytime urban driving scene with clear skies and moderate traffic.",
    "fps": 10,
    "front_wide":{
        "input_path": "/path/to/your/input_video.mp4",
        "control_path": "/path/to/your/hdmap_control.mp4"
    }
}
```

## Configuration Reference

### Experiment: `transfer2_auto_multiview_front_only_post_train`

| Parameter | Value | Description |
|-----------|-------|-------------|
| `model.config.train_sample_views_range` | `[1, 1]` | Forces 1 view per training step |
| `checkpoint.save_iter` | 500 | Save frequency |
| `trainer.max_iter` | 5000 | Default max iterations |
| `model_parallel.context_parallel_size` | WORLD_SIZE | GPUs for context parallelism |

### Dataloader: `example_multiview_front_only_train_data_hdmap`

| Parameter | Value | Description |
|-----------|-------|-------------|
| `camera_keys` | `("camera_front_wide_120fov",)` | Only front camera |
| `resolution_hw` | `(720, 1280)` | 720p output |
| `num_video_frames` | 29 | Frames per clip |
| `folder_to_camera_key` | `ftheta_camera_front_wide_120fov → camera_front_wide_120fov` | Folder mapping |

## FAQ

### Can I switch the dataset without changing code?
Yes. Override at the command line:
```bash
dataloader_train.dataset.dataset_dir=/path/to/new/dataset
```
The new dataset must follow the same folder structure.

### What GPUs do I need?
- **Fine-tuning**: 8x L40 (48GB) or 8x A100 (80GB), or DGX Spark
- **Inference**: 8x L40 or fewer GPUs (adjust `context_parallel_size`)
- **Control re-rendering** (`--rerender-controls`): Any GPU with OpenGL or headless EGL (DGX Spark works)

### Can I use fewer GPUs?
Yes. Adjust `context_parallel_size` (must divide state_t=8 evenly):
```bash
# 4 GPUs
torchrun --nproc_per_node=4 ...
# 1 GPU (for testing only -- very slow)
python -m scripts.train ...
```

### How long does fine-tuning take?
- 2000 iterations on 8x L40: ~1-2 hours
- 5000 iterations on 8x A100: ~2-3 hours

### Why use the multiview pipeline for a single camera?
The multiview checkpoint was specifically trained on AV driving data with HD Map control.
Using it (even for 1 view) gives better driving scene quality than the generic single-view
checkpoint which was trained on broader video data.
