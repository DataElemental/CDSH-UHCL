#!/bin/bash
# Aux-CE pilot: config D, seed 1, same recipe as the ablation, only aux_weight changes (CE on fine+coarse heads).
cd "$(dirname "$0")"; . bin/activate 2>/dev/null
mkdir -p logs
for w in 0.1 1.0; do
  name=auxD_w${w}_cifar100_r18
  python run.py --config configs/abl_D.json --seed 1 --set aux_weight=$w experiment_name=$name results_dir=./results_aux \
     > logs/${name}_seed1.log 2>&1 \
    && echo "$(date +%T) $name OK" >> logs/progress_aux.txt || echo "$(date +%T) $name FAILED" >> logs/progress_aux.txt
done
