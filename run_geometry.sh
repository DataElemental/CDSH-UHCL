#!/bin/bash
# Geometry measurements for all ablation checkpoints (A-E, seeds 1-3) and the unseen-OOD retrains
# (C, D, E trained with CIFAR-10 only). Waits for run_unseen.sh to finish so only one GPU job runs.
#   nohup setsid ./run_geometry.sh > logs/geometry.log 2>&1 &
cd "$(dirname "$0")"
while pgrep -f run_unseen.sh > /dev/null; do sleep 120; done
echo "$(date +%T) unseen chain finished, starting geometry" >> logs/progress_geometry.txt

for seed in 1 2 3; do
  for k in A B C D E; do
    python geometry.py --config configs/abl_$k.json \
      --ckpt content/checkpoints/abl${k}_cifar100_r18_seed${seed}_last.pth \
      --out results_geometry/${k}_seed${seed} --seed $seed \
      > logs/geo_${k}_seed${seed}.log 2>&1 \
      && echo "$(date +%T) geo $k seed$seed OK" >> logs/progress_geometry.txt \
      || echo "$(date +%T) geo $k seed$seed FAILED" >> logs/progress_geometry.txt
  done
  for k in C D E; do
    python geometry.py --config configs/abl_$k.json --set outlier_dataset=cifar10 \
      --ckpt content/checkpoints/unseen${k}_cifar100_r18_seed${seed}_last.pth \
      --out results_geometry_unseen/${k}_seed${seed} --seed $seed \
      > logs/geo_unseen_${k}_seed${seed}.log 2>&1 \
      && echo "$(date +%T) geo unseen $k seed$seed OK" >> logs/progress_geometry.txt \
      || echo "$(date +%T) geo unseen $k seed$seed FAILED" >> logs/progress_geometry.txt
  done
done

python plot_geometry.py --dir results_geometry --out figures/geometry
python plot_geometry.py --dir results_geometry_unseen --out figures/geometry_unseen
echo "$(date +%T) geometry done" >> logs/progress_geometry.txt
