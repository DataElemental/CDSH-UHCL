#!/bin/bash
# Phase 5: flat CIFAR-100 (no f-/c- levels: anchor, f+, neg, ood, noise), SVHN as the only OOD source.
# flat_D = UHCL objective, flat_DCE = + auxiliary cross-entropy (w=0.1). Waits for run_adapt.sh. Restartable.
#   nohup setsid ./run_flat.sh > logs/flat.log 2>&1 &
cd "$(dirname "$0")"; . bin/activate 2>/dev/null
while pgrep -f run_adapt.sh > /dev/null; do sleep 120; done
PROG=logs/progress_flat.txt
for seed in 1 2 3; do for k in flat_D flat_DCE; do
  name=$(python -c "import json;print(json.load(open('configs/$k.json'))['experiment_name'])")
  grep -q " $name seed$seed OK" $PROG 2>/dev/null && continue
  ck=content/checkpoints/${name}_seed${seed}_last.pth; mode=""
  [ -f "$ck" ] && mode="--eval-only --set resume_ckpt_path=$ck"
  python run.py --config configs/$k.json --seed $seed $mode >> logs/${name}_seed${seed}.log 2>&1 \
    && echo "$(date +%T) $name seed$seed OK" >> $PROG || echo "$(date +%T) $name seed$seed FAILED" >> $PROG
done; done
echo "$(date +%T) flat done" >> $PROG
