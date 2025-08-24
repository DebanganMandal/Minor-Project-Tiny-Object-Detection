import numpy as np
import matplotlib.pyplot as plt
import torch
import torchvision.transforms as T
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
import os
import sys
import cv2
dq_detr_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, dq_detr_root)
from util.misc import nested_tensor_from_tensor_list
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

# === Choose Image and Preprocess ===
image = Image.open(image_path).convert('RGB')

image_tensor = transform(image).unsqueeze(0).to(device)
H,W = image_tensor.shape[2], image_tensor.shape[3]


nested_input = nested_tensor_from_tensor_list(image_tensor)

# === Forward Pass ===
backbone_out = model.backbone(nested_input)

# backbone_out is a list: [features, positional embeddings]
features, pos_embeddings = backbone_out

# features: list of feature maps at different scales
# print(f"Number of feature maps: {len(features)}")

# for idx, feat in enumerate(features):
#     print(f"Feature {idx} shape: {feat.shape}")

# print(backbone_out)

# resnet_outputs = model.backbone[0].body(image_tensor)   # model.backbone[0] is the ResNet

# for k, v in resnet_outputs.items():
#     print(f"{k}: {v.shape}")

# Suppose feat_map is shape (1, 256, H, W)
feat_map = features[0].tensors  # take first scale feature
feat_map = feat_map.squeeze(0).cpu()  # remove batch dimension

# num_channels_to_plot = 256
# save_dir = './feature_map_visualizations_1'
# os.makedirs(save_dir, exist_ok=True)

# # Plot and Save
# for i in range(num_channels_to_plot):
#     plt.figure(figsize=(6, 6))
#     plt.imshow(feat_map[i].detach().numpy(), cmap='viridis')
#     plt.axis('off')
#     plt.title(f'Feature Map Channel {i}')
    
#     save_path = os.path.join(save_dir, f'feature_map_channel_{i}.png')
#     plt.savefig(save_path, bbox_inches='tight', pad_inches=0.1)
#     plt.close()  # Close figure to save memory

#     print(f"Saved: {save_path}")


channel_idx = 35    # for example, channel 19

# Extract and normalize the selected feature map
selected_feat = feat_map[channel_idx].unsqueeze(0).unsqueeze(0)  # (1, 1, H', W')

# Upsample to image size
selected_feat = F.interpolate(selected_feat, size=(H, W), mode='bilinear', align_corners=False)
selected_feat = selected_feat.detach().squeeze().numpy()

heatmap = (selected_feat - selected_feat.min()) / (selected_feat.max() - selected_feat.min() + 1e-8)
heatmap = np.uint8(255 * heatmap)
heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

# Prepare original image
orig = cv2.cvtColor(np.array(image.resize((W, H))), cv2.COLOR_RGB2BGR)

# Blend heatmap and original image
overlay = (0.5 * orig + 0.5 * heatmap).astype(np.uint8)

# Show
plt.figure(figsize=(10, 10))
plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.title(f"Feature Map Channel {channel_idx} Overlay")
save_path = f'overlay_feature_map_channel_{channel_idx}.png'
plt.savefig(save_path, bbox_inches='tight', pad_inches=0.1)
print(f"Saved overlay image to {save_path}")
plt.show()