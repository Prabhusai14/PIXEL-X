# DAUR-Net V4 — KLA Hackathon Submission

DAUR-Net V4 is a lightweight deep-learning image restoration model for degraded
semiconductor/industrial inspection imagery.

## Final model

- Architecture: DAURAblation
- Feature channels: 64
- Residual blocks: 10
- Frequency branch: disabled
- Channel attention: enabled
- Upscaling: 2×
- Training loss: L1 reconstruction loss
- Parameters: 965,205
- Final checkpoint: `models/daur_net_v4_best_psnr.pth`

The selected checkpoint achieved:

- PSNR: **28.7459 dB**
- SSIM: **0.776133**
- Validation samples: **320**

These figures are from the project's independent V4 verification run.

## Repository structure

```text
DAUR-Net-KLA/
├── run.py
├── train.py
├── requirements.txt
├── README.md
├── .gitignore
├── models/
│   └── daur_net_v4_best_psnr.pth
├── src/
│   ├── __init__.py
│   ├── daur_ablation.py
│   └── dataset.py
├── outputs/
└── docs/
    └── model_card.md
```

## Installation

Python 3.11 is recommended.

Install all dependencies with:

```bash
python -m pip install -r requirements.txt
```

The requirements file includes the official PyTorch CUDA 13.0 wheel index
and pins the final runtime dependencies, including `torch==2.13.0+cu130`.

After the environment has been prepared, inference is fully offline. The
final model checkpoint is bundled in `models/` and `run.py` does not download
models, call APIs, or access external services.

## Official evaluator interface

The required entry point is:

```bash
python run.py <input-directory> <output-directory>
```

Example:

```bash
python run.py test_input test_output
```

The input directory must contain `.npy` grayscale images.

The script:

1. Loads the final V4 checkpoint.
2. Reads every `.npy` input.
3. Runs DAUR-Net V4 inference.
4. Performs 2× spatial upscaling.
5. Clips restored values to `[0, 1]`.
6. Saves one `.npy` output for every input using the same filename.

No manual path editing is required.

## Input and output

For the primary KLA task:

```text
Input:  128 × 128 grayscale `.npy`
Output: 256 × 256 grayscale `.npy`
```

Input arrays may contain degraded values outside `[0,1]`; the model input is
therefore not clipped or normalized by the evaluation wrapper.

Output arrays are:

- grayscale
- `float32`
- 2× the input spatial resolution
- clipped to `[0,1]`
- checked for NaN/Inf

## Training from scratch

The original V4 training configuration is reproduced by:

```bash
python train.py <KLA-dataset-root>
```

The dataset root must contain:

```text
<KLA-dataset-root>/
├── NoisyLR/
└── GT/
```

The training split uses a deterministic seed of 42 and a 90/10 train/validation
split, with batch size 8, 30 epochs, AdamW, learning rate `2e-4`, L1 loss and
gradient clipping at 1.0.

## Final checkpoint

Place the final trained checkpoint at:

```text
models/daur_net_v4_best_psnr.pth
```

The repository intentionally contains only the selected final V4 checkpoint,
not the experimental V2/V3/V5 checkpoints.

## Reproducibility test

After installation, create a temporary input directory containing valid KLA
`.npy` files and run:

```bash
python run.py <input-directory> <output-directory>
```

Verify that the output directory contains the same number of `.npy` files and
that the output shape is exactly twice the input shape.

## Hardware

Development and training were performed on an NVIDIA GeForce RTX 3050 Laptop
GPU with 6 GB VRAM.

The KLA evaluator may run the model on an NVIDIA H100 GPU.

## Notes

This submission uses the raw DAUR-Net V4 neural-network output. No external
image refinement or smoothing stage is part of the official inference pipeline.
