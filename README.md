<img src="docs/figures/icml-2019-crnet-banner-compact.png" width="100%" alt="ICML 2019 conference and CRnet project logos">

# Co-Representation Network for Generalized Zero-Shot Learning

Fei Zhang and Guangming Shi · ICML 2019 · Version **1.1.0**

[Paper](https://proceedings.mlr.press/v97/zhang19l.html) · [PDF](https://proceedings.mlr.press/v97/zhang19l/zhang19l.pdf) · [Pretrained checkpoints](https://drive.google.com/open?id=1a1cAG1iOZQAUPoxLG96_xZiW21Him4wS)

CRnet addresses the tendency of generalized zero-shot classifiers to favor seen classes. Its cooperation module clusters seen-class attributes into semantic fields and sums the outputs of the corresponding experts to produce a visual anchor for each class. Its relation module scores each anchor against a ResNet-101 image feature. At evaluation time, both seen and unseen classes are candidates.

![CRnet architecture showing the cooperation and relation modules](docs/figures/crnet-architecture.png)

*CRnet architecture from Figure 3 of the [ICML 2019 paper](https://proceedings.mlr.press/v97/zhang19l/zhang19l.pdf#page=5).*

## Environment

Use **Linux x86-64**, **CPython 3.6**, and an NVIDIA GPU and driver compatible with **CUDA 9.0**. Training and evaluation both use CUDA.

From the repository root, create a virtual environment and install the pinned dependencies.

```bash
python3.6 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip==21.3.1
python -m pip install -r requirements.txt
```

The requirements file pins NumPy, SciPy, and scikit-learn and installs the official PyTorch 0.4.1 wheel for CPython 3.6 on Linux x86-64 with CUDA 9.0. The `--gpu` option selects the CUDA device. [PyTorch wheel archive](https://download.pytorch.org/whl/cu90/torch_stable.html)

## Dataset

CRnet uses the precomputed 2,048-dimensional ResNet-101 features and proposed splits from Xian et al. [Download xlsa17.zip](https://datasets.d2.mpi-inf.mpg.de/xian/xlsa17.zip)

From `xlsa17/data/`, put the `res101.mat` and `att_splits.mat` files for each dataset you use under `data/<dataset>/`. Use the folder names `CUB`, `AwA2`, `APY`, and `SUN` to match the command-line values. The archive's `AWA2` files go in `data/AwA2/`.

```text
data/
└── CUB/
    ├── res101.mat
    └── att_splits.mat
```

## Train and evaluate

Run from the repository root.

```bash
python -m crnet train --dataset CUB
python -m crnet evaluate --dataset CUB
```

| Option | Default | Purpose |
| --- | --- | --- |
| `--dataset` | Required | One of `CUB`, `AwA2`, `APY`, or `SUN` |
| `--data-root` | `data/` | Parent directory of the dataset folders |
| `--model-dir` | `models/` | Directory for the `<dataset>_CM.pkl` and `<dataset>_RM.pkl` checkpoints |
| `--log-dir` | `logs/` | Directory for timestamped run logs |
| `--gpu` | `0` | CUDA device index |

Training logs loss every 100 episodes and reports GZSL metrics every 2,000 episodes. It saves both modules whenever the harmonic mean improves. To evaluate a published checkpoint, place its two `.pkl` files in the model directory and run the same `evaluate` command.

## Paper results

The paper reports mean per-class top-1 accuracy for seen and unseen classes and their harmonic mean, H. The table lists the four datasets supported by this repository. [ICML 2019 paper, Table 1](https://proceedings.mlr.press/v97/zhang19l/zhang19l.pdf#page=6)

| Dataset | Seen (%) | Unseen (%) | H (%) |
| --- | ---: | ---: | ---: |
| CUB | 56.8 | 45.5 | **50.5** |
| AwA2 | 78.8 | 52.6 | **63.1** |
| aPY | 68.4 | 32.4 | **44.0** |
| SUN | 36.5 | 34.1 | **35.3** |

## Repository layout

| Path | Contents |
| --- | --- |
| `crnet/__main__.py` | Command-line entry point and logging |
| `crnet/config.py` | Dataset-specific training settings |
| `crnet/data.py` | xlsa17 features, class attributes, and splits |
| `crnet/model.py` | Cooperation and relation modules |
| `crnet/train.py`, `crnet/evaluate.py` | Training and GZSL evaluation |
| `net.py` | Legacy module path for published checkpoints |
| `requirements.txt` | Pinned Python dependencies for the CUDA environment |
| `docs/training-logs/` | Archived experiment logs |

## Citation

```bibtex
@inproceedings{zhang2019co,
  title     = {Co-Representation Network for Generalized Zero-Shot Learning},
  author    = {Zhang, Fei and Shi, Guangming},
  booktitle = {Proceedings of the 36th International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {97},
  pages     = {7434--7443},
  year      = {2019},
  url       = {https://proceedings.mlr.press/v97/zhang19l.html}
}
```
