#!/bin/bash
# Adaptation for the baselines, same protocol as run_adapt.sh: start from the CIFAR-10-only checkpoints
# (blOE_c10 / blSupCon_c10), train ONE epoch at lr 1e-5 with SVHN only ("sep") or CIFAR-10+SVHN ("joint").
#   nohup setsid ./run_adapt_baselines.sh > logs/adapt_bl.log 2>&1 &
cd "$(dirname "$0")"; . bin/activate 2>/dev/null
PROG=logs/progress_adapt_bl.txt
for seed in 1 2 3; do for m in oe supcon; do for mode in sep joint; do
  name=adaptbl_${m}_${mode}_cifar100_r18
  grep -q " $name seed$seed OK" $PROG 2>/dev/null && continue
  [ $mode = sep ] && ood=svhn || ood=both
  [ $m = oe ] && src=blOE_c10 || src=blSupCon_c10
  python baselines.py --config configs/bl_$m.json --seed $seed \
    --set epochs=1 lr=1e-5 outlier_dataset=$ood probe_ood=both experiment_name=$name results_dir=./results_adapt_bl \
          resume_ckpt_path=content/checkpoints/${src}_cifar100_r18_seed${seed}_last.pth \
    >> logs/${name}_seed${seed}.log 2>&1 \
    && echo "$(date +%T) $name seed$seed OK" >> $PROG || echo "$(date +%T) $name seed$seed FAILED" >> $PROG
done; done; done
echo "$(date +%T) adapt baselines done" >> $PROG
