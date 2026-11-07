#!/bin/bash
# Phase 4: adaptation. Start from the CIFAR-10-only checkpoints (unseen{C,D,E}), train ONE epoch with
#   sep   = SVHN as the only OOD source   (outlier_dataset=svhn)
#   joint = CIFAR-10 + SVHN               (outlier_dataset=both)
# lr 1e-5 (cosine to 1e-6 over the one epoch). Restartable: finished runs are skipped.
#   nohup setsid ./run_adapt.sh > logs/adapt.log 2>&1 &
cd "$(dirname "$0")"; . bin/activate 2>/dev/null
PROG=logs/progress_adapt.txt
for seed in 1 2 3; do for k in D C E; do for mode in sep joint; do
  name=adapt${k}_${mode}_cifar100_r18
  grep -q " $name seed$seed OK" $PROG 2>/dev/null && continue
  [ $mode = sep ] && ood=svhn || ood=both
  python run.py --config configs/abl_$k.json --seed $seed \
    --set epochs=1 lr=1e-5 outlier_dataset=$ood probe_ood=both run_noise_trajectory=false experiment_name=$name \
          results_dir=./results_adapt resume_ckpt_path=content/checkpoints/unseen${k}_cifar100_r18_seed${seed}_last.pth \
    >> logs/${name}_seed${seed}.log 2>&1 \
    && echo "$(date +%T) $name seed$seed OK" >> $PROG || echo "$(date +%T) $name seed$seed FAILED" >> $PROG
done; done; done
echo "$(date +%T) adapt done" >> $PROG
