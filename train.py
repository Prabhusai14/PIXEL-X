import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from torch.utils.data import DataLoader, Subset

from src.dataset import KLARestorationDataset
from src.daur_ablation import DAURAblation


SEED = 42
BATCH_SIZE = 8
EPOCHS = 30
LEARNING_RATE = 2e-4


def main():
    parser = argparse.ArgumentParser(description="Train DAUR-Net V4")
    parser.add_argument("dataset_root", help="KLA paired dataset root containing NoisyLR/ and GT/")
    parser.add_argument(
        "--output-dir", default="models", help="Directory for checkpoints"
    )
    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = KLARestorationDataset(args.dataset_root)
    indices = list(range(len(dataset)))
    random.Random(SEED).shuffle(indices)

    val_size = int(len(dataset) * 0.10)
    val_indices = indices[:val_size]
    train_indices = indices[val_size:]

    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=0, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=1, shuffle=False, num_workers=0
    )

    model = DAURAblation(
        channels=64,
        num_blocks=10,
        use_frequency=False,
        use_attention=True,
    ).to(device)

    parameter_count = sum(p.numel() for p in model.parameters())
    if parameter_count != 965205:
        raise RuntimeError(f"Unexpected V4 parameter count: {parameter_count}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    best_val_loss = float("inf")
    best_psnr = -float("inf")
    best_ssim = -float("inf")

    print("=" * 70)
    print("DAUR-NET V4 TRAINING")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Dataset: {len(dataset)} paired samples")
    print(f"Training: {len(train_dataset)}")
    print(f"Validation: {len(val_dataset)}")
    print(f"Parameters: {parameter_count:,}")

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0

        for batch in train_loader:
            degraded = batch["degraded"].to(device, non_blocking=True)
            gt = batch["gt"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            prediction = model(degraded)
            loss = F.l1_loss(prediction, gt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()

        train_loss /= len(train_loader)

        model.eval()
        val_loss = 0.0
        psnr_values = []
        ssim_values = []

        with torch.no_grad():
            for batch in val_loader:
                degraded = batch["degraded"].to(device)
                gt = batch["gt"].to(device)

                prediction = model(degraded)
                val_loss += F.l1_loss(prediction, gt).item()

                prediction_np = np.clip(
                    prediction.squeeze().cpu().numpy(), 0.0, 1.0
                )
                gt_np = gt.squeeze().cpu().numpy()

                psnr_values.append(
                    peak_signal_noise_ratio(gt_np, prediction_np, data_range=1.0)
                )
                ssim_values.append(
                    structural_similarity(
                        gt_np, prediction_np, data_range=1.0
                    )
                )

        val_loss /= len(val_loader)
        mean_psnr = float(np.mean(psnr_values))
        mean_ssim = float(np.mean(ssim_values))

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.5f} | "
            f"Val Loss: {val_loss:.5f} | "
            f"PSNR: {mean_psnr:.4f} dB | "
            f"SSIM: {mean_ssim:.6f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                model.state_dict(),
                output_dir / "daur_net_v4_best_loss.pth"
            )

        if mean_psnr > best_psnr:
            best_psnr = mean_psnr
            torch.save(
                model.state_dict(),
                output_dir / "daur_net_v4_best_psnr.pth"
            )

        if mean_ssim > best_ssim:
            best_ssim = mean_ssim
            torch.save(
                model.state_dict(),
                output_dir / "daur_net_v4_best_ssim.pth"
            )

    print("=" * 70)
    print("TRAINING COMPLETE")
    print(f"Best PSNR: {best_psnr:.4f} dB")
    print(f"Best SSIM: {best_ssim:.6f}")
    print(f"Best Val Loss: {best_val_loss:.6f}")
    print("=" * 70)


if __name__ == "__main__":
    main()
