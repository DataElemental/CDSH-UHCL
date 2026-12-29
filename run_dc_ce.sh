#!/bin/bash
# D_c + aux CE (0.1) and OE + matched noisy augmentation, seed $1: train + evaluate (+ geometry for D_c+CE)
cd "$(dirname "$0")"; . bin/activate 2>/dev/null
seed=${1:-1}
name=auxDc_w0.1_cifar100_r18
python run.py --config configs/abl_Dc.json --seed $seed --set aux_weight=0.1 experiment_name=$name results_dir=./results_aux > logs/${name}_seed${seed}.log 2>&1 \
  && python geometry.py --config configs/abl_Dc.json --ckpt content/checkpoints/${name}_seed${seed}_last.pth --out results_geometry_aux/Dc_w0.1_seed${seed} --seed $seed > logs/geo_${name}_seed${seed}.log 2>&1 \
  && echo "$(date +%T) $name seed$seed OK" >> logs/progress.txt || echo "$(date +%T) $name seed$seed FAILED" >> logs/progress.txt
python baselines.py --config configs/bl_oec.json --seed $seed > logs/blOEc_seed${seed}.log 2>&1 \
  && echo "$(date +%T) blOEc seed$seed OK" >> logs/progress.txt || echo "$(date +%T) blOEc seed$seed FAILED" >> logs/progress.txt
