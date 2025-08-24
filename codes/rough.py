import numpy as np
import matplotlib.pyplot as plt
import torch
import torchvision.transforms as T
from PIL import Image, ImageDraw, ImageFont
import os
import sys
dq_detr_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, dq_detr_root)
from util.slconfig import SLConfig
# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Setup paths
checkpoint_path_model = '../../logs/DQ_train_visdrone/checkpoint.pth'
checkpoint_eval = '../../logs/DQ_train_visdrone/eval/latest.pth'
config_path = '../../config/DQ_5scale.py'
val_dir = '../../visdrone/val2017'
image_path = '../../visdrone/val2017/0000001_03499_d_0000006.jpg'  # Change to your image path
image_files = [f for f in os.listdir(val_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
output_dir = './outputs_rough'
os.makedirs(output_dir, exist_ok=True)


# Add model path
sys.path.append('..')

# === 1. Load model ===
from main_aitod import build_model_main, get_args_parser

args = get_args_parser().parse_args([
    '--output_dir', output_dir,
    '-c', config_path,
    '--dataset_file', 'visdrone',
    '--coco_path', '../visdrone',
    '--resume', checkpoint_path_model,
])
cfg = SLConfig.fromfile(config_path)
if hasattr(args, 'options') and args.options is not None:
    cfg.merge_from_dict(args.options)

# Add config values to args
cfg_dict = cfg._cfg_dict.to_dict()
for k, v in cfg_dict.items():
    if not hasattr(args, k):
        setattr(args, k, v)


model, criterion, postprocessors = build_model_main(args)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
model.eval()

# Load checkpoint weights
checkpoint = torch.load(checkpoint_path_model, map_location='cpu')
state_dict = checkpoint['model']
model.load_state_dict(checkpoint['model'])

# === 2. Preprocess Image ===
transform = T.Compose([
    T.Resize(800),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225])
])

categories = [
    {"id": 0, "name": "ignored regions"},
    {"id": 1, "name": "pedestrian"},
    {"id": 2, "name": "people"},
    {"id": 3, "name": "bicycle"},
    {"id": 4, "name": "car"},
    {"id": 5, "name": "van"},
    {"id": 6, "name": "truck"},
    {"id": 7, "name": "tricycle"},
    {"id": 8, "name": "awning-tricycle"},
    {"id": 9, "name": "bus"},
    {"id": 10, "name": "motor"},
    {"id": 11, "name": "others"}
]

print(model.transformer.decoder)

# === 1. Forward Hooks to capture activations ===
activations = {}

def get_activation(name):
    def hook(model, input, output):
        activations[name] = output.detach()
    return hook

# Register hooks
model.transformer.CCM.conv1.register_forward_hook(get_activation('conv1'))
model.transformer.CCM.ccm.register_forward_hook(get_activation('ccm'))
model.transformer.CCM.linear.register_forward_hook(get_activation('linear'))

# === 2. Choose Image and Preprocess ===
image = Image.open(image_path).convert('RGB')

image_tensor = transform(image).unsqueeze(0).to(device)

# === 3. Forward Pass ===
# torch.cuda.empty_cache()
outputs = model(image_tensor)

# print(outputs.keys())

logits = outputs['pred_logits']
probs = logits.softmax(-1)
# print(probs)
scores, labels = probs.max(-1)
# print(scores)
# print(labels)
boxes = outputs['pred_boxes']
# print(type(boxes))

CAR_CLASS_ID = 4

class_probs = probs[0, :, CAR_CLASS_ID]    # (num_queries,)
query_idx   = class_probs.argmax().item()

target = logits[0, query_idx, CAR_CLASS_ID]

print(logits)
print(target)

# === 4. Visualize ===

# def normalize_feature_map(fmap):
#     fmap = fmap - fmap.min()
#     fmap = fmap / (fmap.max() + 1e-6)
#     return fmap

# # conv1 activations
# conv1_feat = activations['conv1'].squeeze(0).cpu()  # (C, H, W)

# num_feature_maps = min(8, conv1_feat.shape[0])  # visualize 8 feature maps
# fig, axes = plt.subplots(1, num_feature_maps, figsize=(20, 5))
# for i in range(num_feature_maps):
#     fmap = normalize_feature_map(conv1_feat[i])
#     axes[i].imshow(fmap, cmap='viridis')
#     axes[i].axis('off')
# fig.suptitle('CCM Conv1 Activations')
# plt.tight_layout()
# plt.axis('off')
# plt.show()

# # ccm activations
# ccm_feat = activations['ccm'].squeeze(0).cpu()
# fig, axes = plt.subplots(1, num_feature_maps, figsize=(20, 5))
# for i in range(num_feature_maps):
#     fmap = normalize_feature_map(ccm_feat[i])
#     axes[i].imshow(fmap, cmap='plasma')
#     axes[i].axis('off')
# fig.suptitle('CCM Sequential (ccm) Activations')
# plt.tight_layout()
# plt.axis('off')
# plt.show()

# # linear 4-dim output
# linear_out = activations['linear'].squeeze(0).cpu().numpy()
# print("Output of CCM linear layer (size 4):", linear_out)

# Save the 4-dim output
# np.savetxt(os.path.join(output_dir, "ccm_linear_output.txt"), linear_out)

# print("Visualizations and output saved to", output_dir)