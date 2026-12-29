# Configuration reference

A configuration is a JSON file in `configs/`. Any key can be overridden on the command line; values are parsed as JSON,
so numbers, `true`/`false`, `null` and lists work:
```bash
python run.py --config configs/abl_D.json --seed 2 --set epochs=1 lr=1e-5 outlier_dataset=cifar10
```
A run is named `<experiment_name>_seed<k>`. `--seed` overrides the `seed` key.

## Data and tuple
| Key | Meaning | Reported runs |
|---|---|---|
| `experiment_name` | run name; checkpoint `<ckpt_dir>/<name>_seed<k>_last.pth`, results `<results_dir>/<name>/seed<k>/` | e.g. `ablD_cifar100_r18` |
| `inlier_dataset` | `cifar100` (fine and coarse labels) or `cifar10` (flat; not used in the paper). The evaluation requires `cifar100` | `cifar100` |
| `outlier_dataset` | outlier set of the training tuples: `cifar10`, `svhn` or `both` (all 50 000 CIFAR-10 training images + 50 000 SVHN training images drawn once with NumPy seed 42) | `both`; `cifar10` for the C10-only runs; `svhn` for the flat runs |
| `roles` | tuple positions in order. Valid roles: `anchor f+ f- c- neg ood noise outlier`. `anchor` first; `noise`, if present, last; `neg` = any other fine class; `outlier` = an OOD or a noise image chosen at random per tuple; `f-` and `neg` exclude each other; `c-` needs `cifar100` | A `anchor,f+,neg`; B `anchor,f+,f-,c-`; C B + `ood`; D C + `noise`; E `anchor,f+,f-,c-,outlier` |
| `noise_type` | training and test noise: `uniform` U[0,1) or `gaussian` N(0,1), per value, in the network input space | `uniform` |
| `corrupt` | optional pixel-replacement corruption of tuple members (appendix). Dict with `p_real`, `real_range`: each non-anchor real member is, with probability `p_real`, given a fraction ~U(`real_range`) of noise pixels; `p_noise`, `noise_range`: the noise member is, with probability `p_noise`, a real image (inlier or OOD, 50/50) with a fraction ~U(`noise_range`) of noise pixels | absent; `abl_Dc` and `bl_oec`: 0.1, [0.05, 0.3], 0.1, [0.7, 0.95] |
| `sampler_workers` | DataLoader workers that build tuples (0 = in the main process) | 6 |

## Loss and margins
| Key | Meaning | Reported runs |
|---|---|---|
| `alpha`, `alpha_decay` | base margin and margin decay coefficient (alpha_base and gamma): `alpha_j = alpha * alpha_decay^((N-1)-j)` | 0.5, 0.5 |
| `margin_budget` | margins are rescaled proportionally if their sum exceeds this value; `null` disables the rescaling | 1.0 (default) |
| `margin_mode` | `position`: margins follow the position j (above). `role`: each role keeps its margin from the full 6-position tuple | `position` (default) |
| `aux_weight` | weight w of the auxiliary cross-entropy (fine head, 100 classes, + coarse head, 20 classes, on the raw projector output of every inlier position) | 0; 0.1 for D+CE and `flat_DCE`; 1.0 in one pilot run |

## Model and optimisation
| Key | Meaning | Reported runs |
|---|---|---|
| `depth` | ResNet depth, 18 or 50 | 18 |
| `pretrained` | ImageNet weights (torchvision `IMAGENET1K_V1`) | `true` |
| `embed_dim` | projector output size | 128 |
| `epochs` | training epochs; one epoch = `len(inlier train set)` = 50 000 tuples (UHCL) or images (baselines) | 100 (1 for adaptation) |
| `batch_size` | tuples per batch (UHCL) or inlier images per batch (baselines) | 100 |
| `lr`, `min_lr` | Adam learning rate, cosine-annealed per epoch from `lr` to `min_lr` | 1e-4, 1e-6 (adaptation: 1e-5, 1e-6) |
| `weight_decay` | Adam weight decay | 0 |
| `seed` | seed of Python, NumPy and PyTorch | 1, 2, 3 |
| `resume_ckpt_path` | start training from this checkpoint (adaptation runs), or with `--eval-only` evaluate it | `null` |
| `ckpt_dir`, `results_dir` | output directories | `./content/checkpoints`, `./results` (per experiment family, see the README) |

## Baselines (`bl_*.json`, run by `baselines.py`)
| Key | Meaning | Reported runs |
|---|---|---|
| `method` | `ce`, `oe` or `supcon` | |
| `lam_oe` | weight of the OE term, mean over the outlier batch of logsumexp(logits) - mean(logits) | 0.5 |
| `outlier_batch` | outlier images per step (OE, SupCon) | 100 |
| `noise_frac` | fraction of noise images among the outliers; the rest are OOD images | 0.5 |
| `temp` | SupCon temperature | 0.1 |

The baseline configs also carry `roles`, `alpha` and `alpha_decay`, copied from the UHCL configs; `baselines.py` does
not use them for training.

## Evaluation
| Key | Meaning | Reported runs |
|---|---|---|
| `knn_k` | k of the kNN accuracy and of the kNN OOD score | 20 |
| `probe_epochs`, `probe_lr`, `probe_weight_decay` | linear (and cosine) probes on the frozen embedding: Adam, batch 256 | 100, 1e-3 (default), 0 (default) |
| `three_class_probe_epochs`, `three_class_probe_lr` | three-class probe (inlier / outlier / noise); the three classes are subsampled to the size of the smallest | 100, 1e-3 (default) |
| `probe_ood` | outlier set of the three-class probe: `cifar10`, `svhn` or `both`; default `outlier_dataset`. Classifier-free scores do not use it | default; `run_unseen.sh` sets each value |
| `eval_batch_size` | batch size of feature extraction | 256 |
| `skip_representation` | skip the kNN and probe accuracies | `false` (default) |
| `run_noise_trajectory` | run the corruption trajectory after the evaluation | `true` |
| `noise_trajectory_steps`, `noise_trajectory_samples`, `noise_trajectory_seed` | number of steps, CIFAR-100 test images and generator seed of the trajectory | 50, 2000, 35 |
| `noise_trajectory_kind`, `noise_trajectory_final_alpha_bar` | noise of the trajectory (default `noise_type`) and signal fraction at the last step | `uniform`, 0.0 |
| `run_embedding_plots` | write t-SNE/PCA plots of the embedding to `auxiliary/` | `false` |

`anchors_per_fine` and `num_workers` appear in older configs and are not read by the training code. `device` is set by
the scripts (CUDA if available).

## Outputs
- `<results_dir>/all_runs.csv`: one row per run, columns `<set>_<score>_<metric>` (see the README).
- `<results_dir>/<experiment>/seed<k>/`: `config.json`, `env.json`, `train_history.csv` (per-epoch UHCL loss, auxiliary
  loss and learning rate), `manuscript_results.json` and `auxiliary/`.
- `geometry.py --out PREFIX`: `PREFIX.json` (anchor-view and tuple-view mean cosines, ceilings, held-out loss) and
  `PREFIX.npz` (per-pair cosine samples).

## Tests
`PYTHONPATH=. python tests/test_roles.py` checks every role configuration: sampler output shapes, finite loss and the
margins.
