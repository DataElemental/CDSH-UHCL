# CDSH / UHCL: Contextual Data-Space Hierarchy

Code, configurations and result tables for CDSH / UHCL (manuscript in preparation). Experiments: CIFAR-100 (ID), CIFAR-10 / SVHN / uniform noise (outliers), ImageNet-pretrained
ResNet-18 with a 128-d projector. Developed and run on a single 4 GB laptop GPU (Python 3.14, PyTorch 2.14).

The original exploratory notebooks (`CDSH-UHCL.ipynb`, `cdsh.ipynb`) are kept for reference; the scripts and the `uhcl/` package below
are the maintained implementation.

## Setup
```bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
```
Datasets are downloaded by torchvision into `./data` on first use.

## Method in brief
UHCL trains on *tuples* `[anchor, f+, f-, c-, ood, noise]`: each position is one step farther from the anchor in the label hierarchy and then in the data
space (same fine class, same coarse class, other coarse class, outlier data, unstructured noise). With position-based margins
`alpha_j = 0.5 * 0.5^((N-1)-j)`, a hinge loss on the tuple's similarity matrix orders the cosine similarities of all pairs, and zero loss implies the
ceilings `S_ij <= 1 - sum alpha` analysed in the paper. Embeddings are the L2-normalised 128-d projector outputs. Evaluation uses classifier-free OOD
scores (prototype and kNN; no outliers, head or probe at test time) next to probe-based scores. See `docs/CONFIG.md` for every config key and output file.

## Layout
| Path | Content |
|---|---|
| `uhcl/` | loss (`loss.py`), tuple sampler (`sampler.py`), model, training, evaluation |
| `run.py` | train + evaluate one configuration (`--config`, `--seed`, `--set key=value`, `--eval-only`) |
| `baselines.py` | CE / Outlier Exposure / SupCon baselines on the same backbone |
| `geometry.py`, `plot_geometry.py`, `plot_trajectory.py` | similarity-ladder measurement and figures |
| `make_tables.py` | builds the LaTeX result tables (`--out DIR`, default `paper/tables`) from the result CSVs |
| `configs/` | `abl_A..E` (ablation), `bl_*` (baselines), `flat_*` (flat CIFAR-100), `base.json` |
| `run_*.sh` | the exact job queues used for the paper (one GPU job at a time) |

## Reproducing the paper
```bash
for s in 1 2 3; do ./run_ablation.sh $s; done   # ablation A-E (about 1 h per run)
./run_unseen.sh                                  # held-out SVHN retrains and label-free evaluation
./run_geometry.sh                                # similarity-ladder measurements
./run_baselines.sh                               # CE / OE / SupCon
./run_aux_seeds.sh                               # UHCL + auxiliary CE (aux_weight=0.1); seed 1 via run_auxpilot.sh
./run_adapt.sh                                   # one-epoch adaptation
./run_flat.sh                                    # flat CIFAR-100 + SVHN
python make_tables.py                            # result tables
```
`make_tables.py` reads `results*/all_runs.csv` written by the runs above. Seeds are 1, 2, 3 throughout.


## Tests
```bash
PYTHONPATH=. python tests/test_roles.py
```

## Notes
- One GPU job at a time: the tuple sampler already uses DataLoader workers (`sampler_workers`), and the runs were sized for a 4 GB GPU.
- Python 3.14 uses the forkserver start method: scripts keep their `if __name__ == "__main__"` guard.
- The CE weight of the UHCL+CE variant (`aux_weight=0.1`) was chosen from two values on seed 1 without a validation split (see the accompanying manuscript once published).
- Column names in the result CSVs use the internal names `proto`/`knn` for the classifier-free scores.
- Citation: see `CITATION.cff` (to be updated on publication). License: GPL-3.0 (see `LICENSE`).
