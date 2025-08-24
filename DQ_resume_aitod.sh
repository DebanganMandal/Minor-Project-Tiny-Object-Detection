checkpoint=../checkpoints/checkpoint0018.pth

output_dir=../logs/DQ_train_aitodv2

python ../main_aitod.py \
  --output_dir $output_dir \
  -c ../config/DQ_5scale.py \
  --coco_path ../AI-TOD/aitod \
  --dataset_file aitod_v2 \
  --resume $checkpoint
  # --finetune_ignore class_embed enc_out_class_embed transformer.decoder.class_embed