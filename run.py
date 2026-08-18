import argparse
from pathlib import Path
import sys

import numpy as np
import torch

from src.daur_ablation import DAURAblation


def load_model(checkpoint_path: Path, device: torch.device) -> torch.nn.Module:
    model = DAURAblation(
        channels=64,
        num_blocks=10,
        use_frequency=False,
        use_attention=True,
    ).to(device)

    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    parameter_count = sum(p.numel() for p in model.parameters())
    if parameter_count != 965205:
        raise RuntimeError(
            f"Unexpected V4 parameter count: {parameter_count}. "
            "The repository architecture/checkpoint do not match the final model."
        )

    return model


def validate_input(array: np.ndarray, filename: str) -> np.ndarray:
    array = np.asarray(array)

    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]

    if array.ndim != 2:
        raise ValueError(
            f"{filename}: expected grayscale array with shape (H,W) "
            f"or (H,W,1), got {array.shape}"
        )

    if not np.isfinite(array).all():
        raise ValueError(f"{filename}: input contains NaN or Inf")

    return array.astype(np.float32, copy=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="DAUR-Net V4 KLA evaluation entry point: .npy -> restored .npy"
    )
    parser.add_argument("input_dir", help="Directory containing degraded .npy images")
    parser.add_argument("output_dir", help="Directory for restored .npy images")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    checkpoint = Path(__file__).resolve().parent / "models" / "daur_net_v4_best_psnr.pth"

    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Final checkpoint not found: {checkpoint}\n"
            "Place daur_net_v4_best_psnr.pth in the models/ directory."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(input_dir.glob("*.npy"))
    if not files:
        raise RuntimeError(f"No .npy files found in {input_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    model = load_model(checkpoint, device)
    print("DAUR-Net V4 loaded successfully.")
    print(f"Input files: {len(files)}")

    with torch.inference_mode():
        for index, input_path in enumerate(files, start=1):
            image = validate_input(np.load(input_path), input_path.name)

            tensor = torch.from_numpy(image).unsqueeze(0).unsqueeze(0).to(device)
            prediction = model(tensor)

            output = prediction.squeeze(0).squeeze(0).detach().cpu().numpy()
            output = np.asarray(output, dtype=np.float32)

            expected_shape = (image.shape[0] * 2, image.shape[1] * 2)
            if output.shape != expected_shape:
                raise RuntimeError(
                    f"{input_path.name}: expected output shape {expected_shape}, "
                    f"got {output.shape}"
                )

            output = np.clip(output, 0.0, 1.0).astype(np.float32)

            if not np.isfinite(output).all():
                raise RuntimeError(f"{input_path.name}: output contains NaN or Inf")

            np.save(output_dir / input_path.name, output)

            if index % 50 == 0 or index == len(files):
                print(f"Processed {index}/{len(files)}")

    saved = sorted(output_dir.glob("*.npy"))
    if len(saved) != len(files):
        raise RuntimeError(
            f"Output count mismatch: {len(files)} inputs, {len(saved)} outputs"
        )

    print("Inference complete.")
    print(f"Outputs: {output_dir}")
    print(f"Output files: {len(saved)}")


if __name__ == "__main__":
    main()
