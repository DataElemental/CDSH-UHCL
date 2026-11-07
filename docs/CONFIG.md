# Configuration reference

Configs are JSON files in `configs/`; any key can be overridden on the command line: `python run.py --config configs/abl_D.json --seed 2 --set epochs=1 lr=1e-5`
(values are parsed as JSON, so `true`, `null`, lists and numbers work). Each run is identified by `experiment_name` + `_seed<k>`.

| Key | Meaning | Paper setting |
|---|---|---|
| `experiment_name` | run name; checkpoint `ckpt_dir/<name>_seed<k>_last.pth`, results `results_dir/<name>/seed<k>/` | `ablA..E_cifar100_r18` |
| `inlier_dataset` | `cifar100` (fine + coarse labels) or `cifar10` | `cifar100` |
| `outlier_dataset` | OOD source in training tuples: `cifar10`, `svhn`, `both` | `both` (`cifar10` for held-out SVHN) |
| `probe_ood` | OOD source used to fit the three-class probe (not used by the classifier-free scores) | as `outlier_dataset` or `both` |
| `roles` | tuple positions in order, e.g. `["anchor","f+","f-","c-","ood","noise"]`. Valid: `anchor f+ f- c- neg ood noise outlier` (`neg` = flat negative, `outlier` = random OOD/noise; `noise` must be last) | A: `anchor,f+,neg`; B: `anchor,f+,f-,c-`; C: + `ood`; D: + `noise`; E: `anchor,f+,f-,c-,outlier` |
| `alpha`, `alpha_decay` | outermost margin and per-level decay: `alpha_j = alpha * decay^((N-1)-j)` (rescaled if the sum exceeds 1) | 0.5, 0.5 |
| `margin_mode` | `position` (default) or `role` | `position` |
| `aux_weight` | weight of an auxiliary cross-entropy on fine/coarse heads (D+CE) | 0 (0.1 for D+CE) |
| `depth`, `pretrained`, `embed_dim` | ResNet depth (18/50), ImageNet weights, projector output size | 18, true, 128 |
| `epochs`, `batch_size`, `lr`, `min_lr`, `weight_decay` | Adam with cosine decay from `lr` to `min_lr`; one epoch = 50 000 tuples | 100, 100, 1e-4, 1e-6, 0 |
| `sampler_workers` | DataLoader workers that build tuples | 6 |
| `knn_k` | k of the kNN accuracy and kNN OOD score | 20 |
| `probe_epochs`, `three_class_probe_epochs` | probe training epochs on frozen embeddings | 100 |
| `noise_type` | `uniform` U[0,1) (paper) or `gaussian` | `uniform` |
| `run_noise_trajectory`, `noise_trajectory_*` | corruption-trajectory evaluation (steps, number of images, seed) | 50 steps, 2000 images |
| `resume_ckpt_path` | start training from, or (with `--eval-only`) evaluate, this checkpoint | null |

Baseline configs (`bl_*.json`, run by `baselines.py`) add `method` (`ce`, `oe`, `supcon`), `lam_oe` (OE weight, 0.5), `noise_frac` and
`outlier_batch` (outlier batch composition and size), and `temp` (SupCon temperature, 0.1).

## Outputs
- `results/all_runs.csv` (per results dir): one row per run; columns `<set>_<score>_<metric>`. `*_proto_*` and `*_knn_*` are the classifier-free
  scores of the paper, `*_generic_*` / `*_specific_*` / `*_3class_*` are probe-based, `noise_*_AUROC` noise tests, `knn_fine_acc` etc. inlier accuracy.
- `<results_dir>/<experiment>/seed<k>/`: full evaluation JSON, `config.json`, `train_history.csv`.
- `geometry.py` writes `<out>.json` (cosines, ceilings, held-out loss) and `<out>.npz` (raw cosine samples).

## Tests
`PYTHONPATH=. python tests/test_roles.py` checks every role configuration (sampler shapes, finite loss, margins).
