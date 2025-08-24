#!/bin/bash

# Paths
CHECKPOINT=../logs/DQ_train_visdrone/checkpoint0017.pth
OUTPUT_DIR=../logs/DQ_resume_visdrone
CONFIG=../config/DQ_5scale.py
COCO_PATH=../visdrone

# Run training with resume
python ../main_aitod.py \
  --output_dir $OUTPUT_DIR \
  --config_file $CONFIG \
  --coco_path $COCO_PATH \
  --dataset_file visdrone \
  --resume $CHECKPOINT \
  --finetune_ignore class_embed enc_out_class_embed transformer.decoder.class_embed \
  --device cuda \
  --num_workers 10 