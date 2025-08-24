#!/bin/bash

# checkpoint=../logs/DQ_train_aitodv2/checkpoint.pth
checkpoint=../checkpoints/dqdetr_best305_aitod.pth

python ../main_aitod.py \
  --output_dir ../logs/DQ_eval_aitodv2 \
  -c ../config/DQ_5scale.py \
  --coco_path ../AI-TOD/aitod \
  --dataset_file aitod_v2 \
  --eval \
  --save_results \
  --resume $checkpoint \
  --options dn_scalar=100 embed_init_tgt=False \
           dn_label_coef=1.0 dn_bbox_coef=1.0 use_ema=False \
           dn_box_noise_scale=1.0