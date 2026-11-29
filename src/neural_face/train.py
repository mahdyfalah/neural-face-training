import argparse
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from .dataset import DummyDataset
from .models import TinyMLP


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TinyMLP(hidden=cfg["hidden"]).to(device)
    loader = DataLoader(DummyDataset(), batch_size=cfg["batch_size"], shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])

    for epoch in range(cfg["epochs"]):
        total = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            loss = torch.nn.functional.l1_loss(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(f"epoch {epoch + 1}/{cfg['epochs']} loss {total / len(loader):.4f}")

    out = Path(cfg["checkpoint_dir"])
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "hidden": cfg["hidden"]}, out / "last.pt")


if __name__ == "__main__":
    main()
