import argparse
import json
from pathlib import Path

import torch

FORMAT_VERSION = 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/last.pt")
    parser.add_argument("--out", default="exports/model")
    args = parser.parse_args()

    state = torch.load(args.checkpoint, map_location="cpu")["model"]
    tensors = []
    blob = bytearray()
    for name, t in state.items():
        data = t.detach().float().contiguous().numpy().astype("<f4").tobytes()
        tensors.append({"name": name, "shape": list(t.shape), "dtype": "f32", "offset": len(blob)})
        blob += data

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".bin").write_bytes(blob)
    out.with_suffix(".json").write_text(json.dumps({"version": FORMAT_VERSION, "tensors": tensors}, indent=2))
    print(f"wrote {out.with_suffix('.bin')} ({len(blob)} bytes) and {out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
