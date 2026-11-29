# neural-face-training

Training code for my thesis on real-time neural face rendering. It trains small networks on public face data and
exports the weights for a real-time renderer to load.

Related repositories:

- [VulkanNR](https://github.com/mahdyfalah/VulkanNR): Vulkan renderer that will run the exported networks.
- [Vienna-WebGPU-Engine](https://github.com/mahdyfalah/Vienna-WebGPU-Engine): fork of the supervisor's WebGPU engine (alternative runtime, project plan).

## Setup

Requires Python 3.11+.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

For GPU training, install the CUDA build of PyTorch first (see https://pytorch.org/get-started/locally/).

## Layout

```
configs/           training settings (YAML)
data/              datasets, renders (not in git)
checkpoints/       training outputs (not in git)
exports/           exported weights for the renderer (not in git)
src/neural_face/
    models.py      network definitions
    dataset.py     dataset loading
    train.py       training loop
    export.py      write weights as .bin + .json
```

## Usage

```powershell
$env:PYTHONPATH = "src"
python -m neural_face.train --config configs/default.yaml
python -m neural_face.export --checkpoint checkpoints/last.pt --out exports/model
```

The template trains a tiny MLP on random data, so you can check that the whole chain (train, export) runs. Replace
`dataset.py` and `models.py` with the real ones.

## Weight format

`export.py` writes two files per model:

- `model.json`: format version, layer names, shapes and dtype.
- `model.bin`: raw little-endian tensors, in the order listed in the JSON.

Keep the format version in the JSON up to date; the renderer checks it.

## Data

Datasets are not stored in git and each has its own licence (most are non-commercial research only). Put them under
`data/` and check the licence before use. See the thesis project plan for the list of planned datasets.
