"""Convert a PyTorch state-dictionary checkpoint to Safetensors.

Usage:
    python scripts/convert_pth_to_safetensors.py input.pth output.safetensors
"""

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def convert_checkpoint(source: Path, destination: Path) -> None:
    # weights_only=True restricts loading to tensors and safe primitive types.
    state_dict = torch.load(source, map_location="cpu", weights_only=True)

    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError("Expected a non-empty state-dictionary mapping.")

    if not all(isinstance(key, str) and isinstance(value, torch.Tensor)
               for key, value in state_dict.items()):
        raise TypeError("Checkpoint must map string keys directly to tensors.")

    tensors = {
        key: value.detach().cpu().contiguous()
        for key, value in state_dict.items()
    }

    destination.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(destination))

    # Re-open and compare every tensor to verify the conversion.
    converted = load_file(str(destination), device="cpu")
    if set(tensors) != set(converted):
        raise RuntimeError("Tensor keys changed during conversion.")

    for key, original in tensors.items():
        if not torch.equal(original, converted[key]):
            raise RuntimeError(f"Tensor mismatch after conversion: {key}")

    print(f"Converted and verified {len(tensors)} tensors.")
    print(f"Output: {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Input .pth state dictionary")
    parser.add_argument("destination", type=Path, help="Output .safetensors file")
    args = parser.parse_args()
    convert_checkpoint(args.source, args.destination)


if __name__ == "__main__":
    main()
