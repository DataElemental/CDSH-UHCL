#!/bin/bash
# Aux-CE (w=0.1) config D, seeds 2 and 3: train + evaluate + geometry
cd "$(dirname "$0")"; . bin/activate 2>/dev/null
w=0.1; name=auxD_w${w}_cifar100_r18
for seed in 2 3; do
  python run.py --config configs/abl_D.json --seed $seed --set aux_weight=$w experiment_name=$name results_dir=./results_aux > logs/${name}_seed${seed}.log 2>&1 \
    && python geometry.py --config configs/abl_D.json --ckpt content/checkpoints/${name}_seed${seed}_last.pth --out results_geometry_aux/w${w}_seed${seed} --seed $seed > logs/geo_${name}_seed${seed}.log 2>&1 \
    && echo "$(date +%T) $name seed$seed OK" >> logs/progress_aux.txt || echo "$(date +%T) $name seed$seed FAILED" >> logs/progress_aux.txt
done
