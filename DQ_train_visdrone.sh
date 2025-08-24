# checkpoint=../logs/DQ_train_visdrone_2/checkpoint0017.pth
checkpoint=../checkpoints/pretrain_model.pth

python ../main_aitod.py \
  --output_dir ../logs/DQ_train_visdrone_2 \
  -c ../config/DQ_5scale.py \
  --coco_path ../visdrone \
  --dataset_file visdrone \
  --pretrain_model_path $checkpoint 
  # --finetune_ignore class_embed enc_out_class_embed transformer.decoder.class_embed