#!/bin/bash
cd "$(dirname "$0")"; . bin/activate 2>/dev/null
for w in 0.1 1.0; do
  name=auxD_w${w}_cifar100_r18
  python run.py --config configs/abl_D.json --seed 1 --eval-only --set aux_weight=$w experiment_name=$name results_dir=./results_aux resume_ckpt_path=content/checkpoints/${name}_seed1_last.pth > logs/${name}_eval.log 2>&1
  python geometry.py --config configs/abl_D.json --ckpt content/checkpoints/${name}_seed1_last.pth --out results_geometry_aux/w${w}_seed1 --seed 1 > logs/geo_${name}.log 2>&1
  echo "$(date +%T) $name eval+geo done" >> logs/progress_aux.txt
done
