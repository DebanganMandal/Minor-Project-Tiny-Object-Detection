import torch

# Load the checkpoint
eval_checkpoint_path = '../../logs/DQ_train_visdrone_2/checkpoint0017.pth'
# eval_checkpoint_path = '../../checkpoints/dqdetr_best305_aitod.pth'
checkpoint = torch.load(eval_checkpoint_path, map_location='cpu')  # Use 'cuda' if needed

print(checkpoint.keys())

# Print top-level keys
# print("Top-level keys in the checkpoint:")
# print(checkpoint['model'].keys())


