#!/bin/bash

# checkpoint=../checkpoints/pretrain_model.pth
checkpoint=../logs/DQ_train_visdrone_2/checkpoint.pth

python ../main_aitod.py \
  --output_dir ../logs/DQ_eval_visdrone_2 \
  -c ../config/DQ_5scale.py \
  --coco_path ../visdrone \
  --dataset_file visdrone \
  # --finetune_ignore class_embed enc_out_class_embed transformer.decoder.class_embed \
  --eval \
  --save_results \
  --resume $checkpoint \
  --options dn_scalar=100 embed_init_tgt=False \
           dn_label_coef=1.0 dn_bbox_coef=1.0 use_ema=False \
           dn_box_noise_scale=1.0
