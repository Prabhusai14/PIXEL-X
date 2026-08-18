# KLA Evaluator Compliance Checklist

- [x] `python run.py <input-dir> <output-dir>`
- [x] Reads all `.npy` files in the input directory
- [x] Creates the output directory automatically
- [x] One output `.npy` for every input `.npy`
- [x] Output filename matches input filename
- [x] Output is grayscale `(H,W)`
- [x] Output is `float32`
- [x] Output values are clipped to `[0,1]`
- [x] Output is checked for NaN/Inf
- [x] Output resolution is checked to be exactly 2× the input resolution
- [x] Final checkpoint is included in `models/`
- [x] No API keys or runtime external services
- [x] No runtime model downloads
- [x] No manual path editing
- [x] GPU is selected automatically when CUDA is available
- [x] All runtime packages are version-pinned
- [x] `requirements.txt` directly references the official PyTorch CUDA 13.0 wheel index

## Setup

```bash
python -m pip install -r requirements.txt
```

## Inference

```bash
python run.py <input-dir> <output-dir>
```

After setup, inference is offline.
