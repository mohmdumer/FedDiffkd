# FedDiffKD

Code for the paper **"FedDiffKD: Server-Side Knowledge Distillation with a Pretrained Class-Conditional Diffusion Model for Label-Skewed Federated Learning"** by Muhammad Umer Naseem, Hira Nawaz, Faisal Ishfaq and Mateen Yaqoob.

FedDiffKD is a server-side remedy for label skew in federated learning (FL).
A class-conditional DDPM, pretrained once and frozen, fills a bank of labelled synthetic images before training.
In every round, the server distils a class-weighted ensemble of the participating client models into the aggregated model on this bank, so that each class is taught mainly by the clients that hold it.
Clients run plain FedAvg.

This repository contains everything needed to reproduce the paper:

- **Methods:** FedDiffKD and its variants, and the baselines FedAvg, FedProx, SCAFFOLD, FedNova and FedDF, all in one code base with identical local training.
- **Diffusion models:** DDPM training, the DDIM synthetic bank, and per-class FID/KID/precision/recall.
- **Experiments:** the main grid, ablations, and explainability/calibration (Grad-CAM, deletion/insertion, ECE).
- **Outputs:** every table (CSV) and figure in the paper.
- **Logs:** the configuration, learning curve and summary of every run reported in the paper.

## Main results (CIFAR-10, 100 clients, 10 per round, 1000 rounds, 3 seeds)

Final test accuracy (%), mean ± std:

| Method | Dir(0.3) | Dir(0.6) | Dir(1.0) | IID |
| --- | --- | --- | --- | --- |
| FedAvg | 75.90 ± 0.84 | 76.00 ± 0.20 | 76.77 ± 0.41 | 74.80 ± 0.56 |
| FedProx | 75.16 ± 0.72 | 76.48 ± 0.40 | 76.26 ± 0.11 | 73.89 ± 1.30 |
| SCAFFOLD | 82.91 ± 0.10 | 83.57 ± 0.21 | **84.19 ± 0.26** | **83.35 ± 0.17** |
| FedNova | 75.58 ± 0.57 | 76.06 ± 0.45 | 76.37 ± 0.53 | 74.67 ± 0.12 |
| FedDF | 69.54 ± 0.54 | 73.21 ± 0.55 | 73.35 ± 0.37 | 73.60 ± 0.50 |
| **FedDiffKD** | **84.00 ± 0.37** | **84.03 ± 0.13** | 82.57 ± 0.35 | 76.85 ± 0.43 |

All tables of the paper are in [`analysis_out/`](analysis_out/).

## Method names

| Name in the paper | `--method` in the code | Synthetic bank |
| --- | --- | --- |
| FedDiffKD | `feddiffkd_final` | 250 DDIM steps, no FID weighting |
| FedDiffKD-S100 | `feddiffkd_nofid` | 100 DDIM steps, no FID weighting |
| FedDiffKD-FID | `feddiffkd` | 100 DDIM steps, FID class-sampling weights (Eq. 14) |
| FedDiffKD-FID + SCAFFOLD | `feddiffkd_scaffold` | as FedDiffKD-FID, with SCAFFOLD local training |
| FedAvg, FedProx, SCAFFOLD, FedNova, FedDF | `fedavg`, `fedprox`, `scaffold`, `fednova`, `feddf` | – |

The code also contains an experimental FedFTG implementation (`fedftg`). It was **not** used in the paper.

## Installation

Python 3.10 or newer and a CUDA GPU are needed. Install the PyTorch build for your CUDA version first (see [pytorch.org](https://pytorch.org/get-started/locally/)), then the rest:

```bash
git clone https://github.com/mohmdumer/FedDiffkd.git
cd FedDiffkd
pip install torch torchvision          # pick the build for your CUDA version
pip install -r requirements.txt
python download_data.py                 # task datasets and FedDF's public data (MNIST) into ./data
```

The paper used PyTorch 2.14 (CUDA 13.0), torchvision 0.29, diffusers 0.41 and torchmetrics 1.9 on one NVIDIA RTX 5070 (12 GB).

## Pretrained diffusion models

The DDPM checkpoints are too large for the repository (270–550 MB each). They are attached to the [Releases](https://github.com/mohmdumer/FedDiffkd/releases) page. Place them in `ddpm/`:

| File | Trained on | Used for |
| --- | --- | --- |
| `ddpm/cifar10.pt` | CIFAR-10 training set | main CIFAR-10 results |
| `ddpm/fmnist.pt` | Fashion-MNIST training set | Fashion-MNIST results |
| `ddpm/cifar10_frac10.pt` | random 10% of CIFAR-10 (5,000 images) | public-slice experiment |
| `ddpm/cifar10_from_stl10.pt` | STL-10 (9 classes, no frog) | cross-domain experiment |

You can also train them yourself:

```bash
python train_ddpm.py --dataset fmnist --epochs 400
python train_ddpm.py --dataset cifar10 --train-frac 0.1 --epochs 4000     # 10% slice
python train_ddpm.py --dataset cifar10 --source stl10 --epochs 2000       # STL-10 only
```

The synthetic bank (50,000 images) is generated automatically on the first FedDiffKD run of each seed and cached in `ddpm/`.

## Reproducing the paper

All commands are run from the repository root. Every run saves a checkpoint every 10 rounds and resumes when the same command is repeated.

**1. Check the installation** (toy scale, a few minutes):
```bash
python smoke_test.py
```

**2. Per-class FID of the generators** (Table IX; also needed by FedDiffKD-FID):
```bash
python per_class_fid.py --dataset cifar10
python per_class_fid.py --dataset cifar10 --ddim-steps 250 --out fid/cifar10_steps250.json
python per_class_fid.py --dataset fmnist  --ddim-steps 250
```

**3. Main CIFAR-10 grid** (Tables IV–VIII, Figs. 2–4): 4 heterogeneity levels × 3 seeds:
```bash
python run_sweep.py --datasets cifar10 --partitions dir0.3 dir0.6 dir1.0 iid \
    --methods fedavg fedprox scaffold fednova feddf feddiffkd_final feddiffkd_nofid feddiffkd \
    --seeds 42 43 44 --parallel 3
```

A single run:
```bash
python run.py --method feddiffkd_final --dataset cifar10 --partition dir --alpha 0.3 --seed 42 --ddim-steps 250
```

**4. Fashion-MNIST** (Table XIII, Fig. 8):
```bash
python run_sweep.py --datasets fmnist --partitions dir0.3 dir0.6 \
    --methods fedavg fedprox scaffold fednova feddf feddiffkd_final --seeds 42 43 44 --parallel 3
```

**5. Ablations** (Tables X–XII, Fig. 6): FID placement and weight functions, DDIM steps, the 10% public slice and the STL-10 generator:
```bash
python run_ablation.py --list
python run_ablation.py fid_mode fid_weighting ddim_steps public_frac ddpm_source --parallel 3
```

**6. Explainability and calibration** (Table XIV, Figs. 9–11):
```bash
python xai.py --dataset cifar10 --partition dir0.3
python xai.py --dataset cifar10 --partition iid
```

**7. Tables and figures** (CPU only):
```bash
python analysis/aggregate.py --reference feddiffkd_final
python analysis/plots.py --focus dir0.3
python analysis/plots_generative.py
python analysis/ablation.py --partition dir0.6
```

Tables are written to `analysis_out/` (CSV and LaTeX) and figures to `analysis_out/figures/` (PDF and PNG).

## Repository layout

| Path | Content |
| --- | --- |
| `run.py` | One experiment (method × dataset × partition × seed): local training, aggregation, server distillation, evaluation every 5 rounds |
| `run_sweep.py`, `run_ablation.py` | Run grids of experiments, several at once on one GPU |
| `train_ddpm.py` | Trains the server's class-conditional DDPM |
| `per_class_fid.py` | Per-class FID, KID and precision/recall of a DDPM |
| `xai.py` | Grad-CAM, deletion/insertion faithfulness and calibration of trained models |
| `fedbase/algorithms.py` | Local training, aggregation and all FL methods, including the class-weighted teacher (Eqs. 9–12) |
| `fedbase/diffusion.py` | U-Net, DDIM sampler, synthetic bank, FID weights (Eq. 14) |
| `fedbase/partition.py` | IID and Dirichlet client splits |
| `fedbase/data.py`, `models.py`, `metrics.py`, `xai.py` | Datasets, ResNet-18, evaluation metrics, explainability |
| `analysis/` | Statistics (paired t-tests, Holm–Bonferroni, Friedman/Nemenyi), tables and figures |
| `partitions/` | The exact client splits used in the paper (one per dataset, heterogeneity level and seed) |
| `fid/` | Per-class FID/KID/precision/recall of every DDPM |
| `results/`, `results_ablation/` | `config.json`, `history.csv` (every 5 rounds) and `summary.json` of every run in the paper |
| `analysis_out/` | All tables of the paper as CSV |

## Settings

100 clients, 10 per round, 1000 rounds, 5 local epochs, batch size 50, SGD with learning rate 0.1 decayed by 0.998 per round, weight decay 1e-3, gradient clipping at 10, ResNet-18 for 32×32 images, no data augmentation.
Server distillation (FedDF and FedDiffKD): 10 iterations × 5 SGD steps, batch size 256, learning rate 0.01, momentum 0.9, temperature 3.
FedDF uses CIFAR-100 (for CIFAR-10) or MNIST (for Fashion-MNIST) as unlabelled public data, with the same distillation budget as FedDiffKD.

## Citation

If you use this code, please cite the paper:

```bibtex
@article{naseem2026feddiffkd,
  title   = {{FedDiffKD}: Server-Side Knowledge Distillation with a Pretrained Class-Conditional
             Diffusion Model for Label-Skewed Federated Learning},
  author  = {Naseem, Muhammad Umer and Nawaz, Hira and Ishfaq, Faisal and Yaqoob, Mateen},
  journal = {Manuscript under review},
  year    = {2026}
}
```

## License

MIT License; see [LICENSE](LICENSE).
