from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


class KLARestorationDataset(Dataset):

    def __init__(self, dataset_root):
        self.root = Path(dataset_root)

        self.noisy_dir = self.root / "NoisyLR"
        self.gt_dir = self.root / "GT"

        self.files = sorted(
            p.stem for p in self.noisy_dir.glob("*.npy")
            if (self.gt_dir / f"{p.stem}.npy").exists()
        )

        if len(self.files) == 0:
            raise RuntimeError(
                f"No matched KLA pairs found in {self.root}"
            )

        print(f"KLA dataset: {len(self.files)} paired samples")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):

        name = self.files[index]

        noisy = np.load(
            self.noisy_dir / f"{name}.npy"
        ).astype(np.float32)

        gt = np.load(
            self.gt_dir / f"{name}.npy"
        ).astype(np.float32)

        # Verify expected dimensions
        if noisy.shape != (128, 128):
            raise ValueError(
                f"{name}: expected NoisyLR (128,128), "
                f"got {noisy.shape}"
            )

        if gt.shape != (256, 256):
            raise ValueError(
                f"{name}: expected GT (256,256), "
                f"got {gt.shape}"
            )

        # Add grayscale channel dimension
        noisy = torch.from_numpy(noisy).unsqueeze(0)
        gt = torch.from_numpy(gt).unsqueeze(0)

        # IMPORTANT:
        # Do NOT clip or normalize NoisyLR.
        # KLA degraded values may be outside [0,1].
        gt = gt.clamp(0.0, 1.0)

        return {
            "degraded": noisy,
            "gt": gt,
            "name": name
        }