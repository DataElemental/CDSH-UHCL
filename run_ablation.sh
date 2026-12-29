#!/bin/bash
# usage: ./run_ablation.sh SEED [CONFIGS...]   (default A B C D E; also Dc = D trained with partly corrupted tuple members, appendix) -- runs sequentially, one GPU job at a time
cd "$(dirname "$0")"; . bin/activate 2>/dev/null
seed=$1; shift; cfgs=${@:-A B C D E}
mkdir -p logs
for k in $cfgs; do
  python run.py --config configs/abl_$k.json --seed $seed > logs/abl_${k}_seed${seed}.log 2>&1 \
    && echo "$(date +%T) $k seed$seed OK" >> logs/progress.txt || echo "$(date +%T) $k seed$seed FAILED" >> logs/progress.txt
done
