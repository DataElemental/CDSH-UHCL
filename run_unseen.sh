#!/bin/bash
# Stage 1: eval-only on existing A-E checkpoints with the probe fit on ONE OOD set (+ label-free scores).
# Stage 2: retrain C,D,E with CIFAR-10 as the only outlier set (SVHN unseen by backbone and probe).
cd "$(dirname "$0")"; . bin/activate 2>/dev/null
mkdir -p logs; R=./results_unseen
for seed in 1 2 3; do for k in A B C D E; do for po in cifar10 svhn; do
  python run.py --config configs/abl_$k.json --seed $seed --eval-only --set experiment_name=eval${k}_probe${po} \
    resume_ckpt_path=content/checkpoints/abl${k}_cifar100_r18_seed${seed}_last.pth probe_ood=$po \
    skip_representation=true run_noise_trajectory=false results_dir=$R > logs/eval_${k}_${po}_seed${seed}.log 2>&1 \
    && echo "$(date +%T) eval $k $po seed$seed OK" >> logs/progress_unseen.txt || echo "$(date +%T) eval $k $po seed$seed FAILED" >> logs/progress_unseen.txt
done; done; done
for seed in 1 2 3; do for k in C D E; do
  python run.py --config configs/abl_$k.json --seed $seed --set experiment_name=unseen${k}_cifar100_r18 outlier_dataset=cifar10 \
    results_dir=$R > logs/unseen_${k}_seed${seed}.log 2>&1 \
    && echo "$(date +%T) unseen $k seed$seed OK" >> logs/progress_unseen.txt || echo "$(date +%T) unseen $k seed$seed FAILED" >> logs/progress_unseen.txt
done; done
