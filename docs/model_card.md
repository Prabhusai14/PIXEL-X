# DAUR-Net V4 Model Card

## Purpose
Restoration and 2× super-resolution of degraded grayscale semiconductor/industrial inspection imagery.

## Architecture
DAURAblation with 64 feature channels, 10 residual blocks, frequency branch disabled,
channel attention enabled, and PixelShuffle 2× reconstruction.

## Training
3,200 paired KLA samples; 2,880 training and 320 validation samples. Seed 42,
batch size 8, 30 epochs, AdamW at 2e-4, L1 reconstruction loss, gradient clipping 1.0.

## Final validation
PSNR: 28.7459 dB
SSIM: 0.776133
Parameters: 965,205

## Final inference
128×128 -> 256×256 for the primary demonstrated task.

## Limitations
The model was trained on the provided KLA paired distribution. Performance on
other industrial domains is not guaranteed. 256×256 -> 512×512 is supported by
the fully convolutional architecture, but it is not claimed here as a separately
trained KLA benchmark.

## Post-processing
No external refinement or smoothing is part of the official final pipeline.
