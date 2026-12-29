# CDSH-UHCL

Code for the **Contextual Data-Space Hierarchy (CDSH)** and the **Unified Hierarchical Contrastive Loss (UHCL)**: one embedding
that keeps the fine and coarse class structure of the inliers and places outlier data and unstructured noise at ordered
similarity levels beyond them. All experiments use CIFAR-100 as the in-distribution (ID) set, CIFAR-10 and SVHN as outlier
sets and uniform noise.

The code accompanies a manuscript that is currently under review. Citation details will be added here after publication.

## Contents
- [Installation](#installation)
- [Method](#method)
- [Configurations](#configurations)
- [Evaluation protocol](#evaluation-protocol)
- [Reproducing the results](#reproducing-the-results)
- [Rebuilding the tables without retraining](#rebuilding-the-tables-without-retraining)
- [Repository layout](#repository-layout)
- [Outputs](#outputs)
- [Notes on reproducibility](#notes-on-reproducibility)

## Installation
```bash
git clone https://github.com/DataElemental/CDSH-UHCL.git && cd CDSH-UHCL
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=. python tests/test_roles.py          # checks every tuple configuration (no data needed)
```
Tested with Python 3.14.4, PyTorch 2.14.0 (CUDA 13.0), torchvision 0.29.0, NumPy 2.3.5, pandas 2.3.3, SciPy 1.16.3,
scikit-learn 1.7.2 and Matplotlib 3.10.7 on one NVIDIA RTX 3050 Laptop GPU (4 GB). `requirements.txt` gives minimum
versions. CIFAR-100, CIFAR-10 and SVHN are downloaded by torchvision into `./data` on first use.

## Method
**Tuples.** UHCL trains on tuples whose positions run from the innermost level of the hierarchy to the outermost. The full
tuple has six positions:

| Position | Role | Sample |
|---|---|---|
| 0 | `anchor` | a CIFAR-100 training image |
| 1 | `f+` | another image of the anchor's fine class |
| 2 | `f-` | an image of a different fine class in the anchor's coarse class (superclass) |
| 3 | `c-` | an image of a different coarse class |
| 4 | `ood` | an image of the outlier set (CIFAR-10 and SVHN, or CIFAR-10 only) |
| 5 | `noise` | a fresh uniform-noise image, U[0,1) per value, in the network input space |

Each tuple member is augmented independently. One epoch has 50 000 tuples, and each of the 100 fine classes is the anchor
class 500 times per epoch.

**Loss.** With L2-normalised embeddings `z_0, ..., z_{N-1}` and `S_ij = <z_i, z_j>`:

```
L_hier  = sum_{j=1}^{N-1} (1/j) sum_{i=0}^{j-1} (1/(j-i)) sum_{k=i}^{j-1} max(S_kj - S_{i,j-1} + alpha_j, 0)
L_noise = mean over the batch of max(S_{0,N-1}, 0)          (only if the tuple has a noise position)
L_UHCL  = L_hier + L_noise
```

Each hinge asks the level-`j` sample to be less similar to an earlier member `k` than the level-`(j-1)` sample is to
member `i`, by the margin `alpha_j`. For `i = j-1` the reference is the self-similarity `S_{j-1,j-1} = 1`.

**Margins.** `alpha_j = alpha_base * gamma^(N-1-j)`, rescaled proportionally if their sum exceeds 1. All runs use
`alpha_base = gamma = 0.5` (`alpha`, `alpha_decay` in the configs). For `N = 6` this gives no rescaling and:

| Level | `f+` | `f-` | `c-` | `ood` | `noise` |
|---|---|---|---|---|---|
| margin `alpha_j` | 1/32 | 1/16 | 1/8 | 1/4 | 1/2 |
| ceiling `c_j = 1 - sum_{m<=j} alpha_m` | 0.969 | 0.906 | 0.781 | 0.531 | 0.031 |

If every hinge of a tuple is zero, then `S_kj <= c_j` for every `k < j`. The ceiling bounds the similarity of a level-`j`
sample to every earlier member of the tuple, not only to the anchor. It is a necessary condition for zero loss, not a
target position. Shorter tuples get larger inner margins, because the margins depend on the position (flat, `N = 3`:
0.25 and 0.5).

**Model.** An ImageNet-pretrained ResNet-18 (final layer removed) is followed by a projector
Linear(512, 512)-ReLU-Linear(512, 128). The L2-normalised projector output is the embedding used by the loss and by every
score. Classification heads (the auxiliary CE of D+CE, and the CE and OE baselines) are linear layers on the raw,
unnormalised projector output.

**Optimisation.** Adam, learning rate 1e-4 cosine-annealed to 1e-6, no weight decay, 100 epochs, 100 tuples per batch.
For the baselines, 100 inlier images per batch plus an outlier batch of 100 images.

## Configurations
| Config | Tuple roles | Notes |
|---|---|---|
| `abl_A` | anchor, f+, neg | flat negative (any other fine class); no outliers |
| `abl_B` | anchor, f+, f-, c- | inlier hierarchy only; no outliers |
| `abl_C` | B + ood | outlier level |
| `abl_D` | C + noise | full objective, `N = 6` |
| `abl_E` | anchor, f+, f-, c-, outlier | OOD and noise merged into one level (one of them at random per tuple); no noise penalty |
| D+CE | as D | `--set aux_weight=0.1`: adds CE of a fine (100) and a coarse (20) head on the inlier positions |
| `abl_Dc` | as D | appendix: each non-anchor real member is, with probability 0.1, partly corrupted by pixel replacement (5-30% of pixels), and the noise member is, with probability 0.1, a real image with 70-95% of its pixels replaced (`corrupt` key) |
| `bl_ce` | - | cross-entropy on the 100 fine classes, no outliers |
| `bl_oe` | - | CE + 0.5 x Outlier Exposure term on outlier batches (OOD and noise in equal parts) |
| `bl_oec` | - | appendix: `bl_oe` with the same pixel-replacement corruption as `abl_Dc` |
| `bl_supcon` | - | supervised contrastive loss (temperature 0.1, two views per inlier); outliers only as negatives |
| `flat_D`, `flat_DCE` | anchor, f+, neg, ood, noise | flat inlier labels (no coarse levels in the tuple), SVHN as the only outlier set; `flat_DCE` adds CE (w = 0.1) |

`configs/base.json` is a template. The "C10 only" runs use the same configs with `outlier_dataset=cifar10`, which leaves
SVHN unexposed. "C10+SVHN" (`outlier_dataset=both`) uses all 50 000 CIFAR-10 training images and a fixed random subset
of 50 000 SVHN training images (`numpy` seed 42). Every key is documented in [`docs/CONFIG.md`](docs/CONFIG.md).

## Evaluation protocol
Evaluation (`uhcl/evaluate.py`, `evaluate_manuscript`) runs on the frozen embedding after training.

- **Inlier structure:** kNN accuracy (k = 20, cosine, against the training embeddings) and linear-probe accuracy (100
  epochs), each at the fine (100-way) and coarse (20-way) level.
- **Classifier-free OOD scores:** these use no outlier data, no trained head and no probe at test time.
  - *Prototype score:* 1 minus the largest cosine to the 100 fine-class mean directions of the training embeddings.
    It uses the fine labels of the training set.
  - *kNN score:* 1 minus the cosine to the 20th nearest training embedding.
  - In the code and the CSV columns these scores are called `label_free` / `proto` / `knn`.
- **Probe-based score:** a three-class linear probe (inlier / outlier / noise) on the frozen embedding. The score is
  1 minus P(inlier). The outlier class is fitted on `probe_ood`, by default the backbone's outlier set.
- **OOD test sets:** CIFAR-10 test (10 000 images), SVHN test (26 032) and 10 000 noise images, against the CIFAR-100 test
  set (10 000). OOD is the positive class. We report AUROC and FPR@95, the fraction of ID images scored at or above the
  threshold at which 95% of the OOD images are detected.
- **Corruption trajectory:** `x_t = sqrt(abar_t) x + sqrt(1 - abar_t) n`, with one fixed uniform-noise image `n` per
  sample and `abar_t = cos^2(pi t / 2)` over 50 steps, applied to 2000 CIFAR-100 test images.

Training-set embeddings (the kNN bank, the prototypes and the probe training data) are extracted with the training
augmentation: one random augmented view per image. Test images are only resized and normalised.

## Reproducing the results
Each script runs its jobs sequentially, one GPU job at a time. Logs go to `logs/` and checkpoints to
`content/checkpoints/` (about 45 MB each). On the GPU above, one UHCL run (training + evaluation) takes about 1 to 1.25 h.
Seeds are 1, 2 and 3.

| Result | Command | Results directory |
|---|---|---|
| Ablation A-E (inlier metrics) | `for s in 1 2 3; do ./run_ablation.sh $s; done` | `results/` |
| Exposure: classifier-free scores of A-E, C10-only retrains of C, D, E | `./run_unseen.sh` | `results_unseen/` |
| Geometry of the similarity ladder (A-E; C10-only C, D, E) | `./run_geometry.sh` | `results_geometry/`; `results_geometry_unseen/` |
| Corruption trajectory | written by every `run.py` evaluation (`run_noise_trajectory`) | `results/<experiment>/seed<k>/auxiliary/` |
| Baselines CE, OE, SupCon (both outlier sets and C10 only) | `./run_baselines.sh` | `results_baselines/` |
| D+CE (w = 0.1 and 1, seed 1; w = 0.1, seeds 2, 3) | `./run_auxpilot.sh`, `./run_aux_seeds.sh` | `results_aux/`, `results_geometry_aux/` |
| Adaptation to SVHN (one epoch, lr 1e-5): UHCL / baselines | `./run_adapt.sh` / `./run_adapt_baselines.sh` | `results_adapt/`, `results_adapt_bl/` |
| Flat CIFAR-100 | `./run_flat.sh` | `results_flat/` |
| Appendix: D_c+CE and OE with corruption (seed 1) | `./run_dc_ce.sh 1` | `results_aux/`, `results_baselines/` |
| Appendix: pixel replacement on frozen models | `python pixel_trajectory.py`, `python pixel_heads.py`, `python pixel_proto.py` | `results_pixel_traj/`, `results_pixel_heads/`, `results_pixel_proto/` |
| Noise sign for every test image | `python noise_sign_check.py C D E` | printed |

Then build the tables and figures:
```bash
python make_tables.py --out tables                               # default --out paper/tables; tab_ablation, tab_exposure, tab_geometry, tab_baselines,
                                                                 # tab_adapt, tab_adapt_bl, tab_flat (.tex)
python make_pixel_table.py > tables/tab_pixel.tex                # appendix table
python plot_geometry.py --dir results_geometry --out figures     # fig_ladder.pdf, fig_tuple.pdf, fig_hist.pdf
python plot_trajectory.py --out figures/trajectory.pdf           # corruption trajectory
python plot_pixel_proto.py --dir results_pixel_proto --out figures/pixel_proto.pdf
```
A single run: `python run.py --config configs/abl_D.json --seed 1`. Any key can be overridden, for example
`--set epochs=2 experiment_name=smoke`. `--eval-only --set resume_ckpt_path=PATH` evaluates an existing checkpoint.
Trained checkpoints are not part of this repository.

## Rebuilding the tables without retraining
`results_csv/` holds the per-run result rows of every reported run (copies of each `results*/all_runs.csv`) and the
geometry measurements (`results_csv/geometry/*.json`):
```bash
python make_tables.py --csv-dir results_csv --out tables            # the seven main tables
python plot_geometry.py --dir results_csv/geometry --out figures    # fig_ladder.pdf and fig_tuple.pdf
```
`fig_hist.pdf`, the trajectory figures and the appendix table need the raw outputs of the full runs, which are not
included.

## Repository layout
| Path | Content |
|---|---|
| `uhcl/loss.py` | UHCL, tuple roles, margin schedule |
| `uhcl/sampler.py` | tuple construction (`TupleDataset`), pixel-replacement corruption for the appendix |
| `uhcl/model.py` | ResNet backbone + projector |
| `uhcl/data.py` | CIFAR-100 with fine/coarse labels, noise images, transforms |
| `uhcl/experiment.py` | builds datasets, model and roles from a config; checkpoint save/load |
| `uhcl/train.py` | UHCL training loop |
| `uhcl/evaluate.py` | evaluation protocol |
| `uhcl/report.py` | result files and diagnostic plots written during evaluation |
| `run.py` | train and/or evaluate one UHCL configuration |
| `baselines.py` | CE / OE / SupCon on the same backbone, data and schedule |
| `geometry.py` | anchor-view and tuple-view cosines of a checkpoint against the ceilings |
| `noise_sign_check.py` | sign of the cosine between every real test image and 300 noise images |
| `pixel_trajectory.py`, `pixel_heads.py`, `pixel_proto.py`, `make_pixel_table.py` | appendix: pixel replacement on frozen models (cosine and probe, head accuracy, prototype accuracy) |
| `make_tables.py`, `aggregate.py`, `analyze_ablation.py` | tables and seed-matched comparisons from the result CSVs |
| `plot_geometry.py`, `plot_trajectory.py`, `plot_pixel_proto.py` | figures |
| `run_*.sh` | the job queues listed above |
| `configs/` | one JSON file per configuration |
| `results_csv/` | per-run results of every reported run |
| `tests/test_roles.py` | sampler shapes, finite loss and margins for every role configuration |

## Outputs
- `<results_dir>/all_runs.csv`: one row per run. OOD columns are named `<set>_<score>_<metric>` with set `CIFAR10`,
  `SVHN` or `noise`, for example `CIFAR10_proto_AUROC` or `SVHN_knn_FPR_at_95_OOD_recall`.
  - `proto` and `knn` are the classifier-free scores.
  - `generic` (1 - P(inlier)), `specific` (P(outlier)) and `3class_*` come from the three-class probe.
  - `knn_fine_acc`, `linear_coarse_acc` and similar columns are inlier accuracies. `angular_*` (a cosine probe) is
    computed but not reported.
- `<results_dir>/<experiment>/seed<k>/`: `config.json`, `env.json` (date, PyTorch and Python versions, GPU, commit),
  `train_history.csv`, `manuscript_results.json` (full evaluation) and `auxiliary/` (corruption trajectory
  `noise_trajectory.csv` / `.json`, diagnostic plots).
- `geometry.py`: `<out>.json` (mean cosines, ceilings, held-out loss) and `<out>.npz` (per-pair cosine samples).

## Notes on reproducibility
- Every script calls `set_seed` (Python, NumPy, PyTorch). cuDNN is not put in deterministic mode, so GPU reruns with the
  same seed agree closely but not bit for bit.
- The CE weight of D+CE (w = 0.1) was chosen from two values (0.1, 1) on seed 1, on the test sets, without a validation
  split.
- Python 3.14 uses the `forkserver` start method for DataLoader workers, so every script keeps its
  `if __name__ == "__main__"` guard.

## License
GPL-3.0, see [`LICENSE`](LICENSE).
