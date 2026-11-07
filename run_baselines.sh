#!/bin/bash
# Phase 3: CE, OE, SupCon (outliers = CIFAR-10+SVHN+noise), 3 seeds; then OE and SupCon with CIFAR-10-only outliers
# (SVHN unseen). CE needs no second stage. Logs: logs/bl_*.log, progress: logs/progress_baselines.txt
# Restartable: runs already marked OK are skipped, and a run whose checkpoint exists is only evaluated.
cd "$(dirname "$0")"
PROG=logs/progress_baselines.txt
run() { # name config seed experiment_name [extra --set args]
  local name=$1 cfg=$2 seed=$3 exp=$4; shift 4
  grep -q " $name seed$seed OK" $PROG 2>/dev/null && return
  local ckpt=content/checkpoints/${exp}_seed${seed}_last.pth mode=""
  [ -f "$ckpt" ] && mode="--eval-only --set resume_ckpt_path=$ckpt"
  python baselines.py --config configs/$cfg.json --seed $seed "$@" $mode >> logs/bl_${name}_seed${seed}.log 2>&1 \
    && echo "$(date +%T) $name seed$seed OK" >> $PROG \
    || echo "$(date +%T) $name seed$seed FAILED" >> $PROG
}
for seed in 1 2 3; do
  run ce bl_ce $seed blCE_cifar100_r18
  run oe bl_oe $seed blOE_cifar100_r18
  run supcon bl_supcon $seed blSupCon_cifar100_r18
done
for seed in 1 2 3; do
  run oe_c10 bl_oe $seed blOE_c10_cifar100_r18 --set outlier_dataset=cifar10 experiment_name=blOE_c10_cifar100_r18
  run supcon_c10 bl_supcon $seed blSupCon_c10_cifar100_r18 --set outlier_dataset=cifar10 experiment_name=blSupCon_c10_cifar100_r18
done
echo "$(date +%T) baselines done" >> $PROG
