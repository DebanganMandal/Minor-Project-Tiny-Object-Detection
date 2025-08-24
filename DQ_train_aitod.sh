#!/bin/bash

checkpoint=../checkpoints/pretrain_model.pth

python ../main_aitod.py \
  --output_dir ../logs/DQ_train_aitodv2 \
  -c ../config/DQ_5scale.py \
  --coco_path ../AI-TOD/aitod \
  --dataset_file aitod_v2 \
  --pretrain_model_path $checkpoint \
#   --finetune_ignore class_embed enc_out_class_embed transformer.decoder.class_embed