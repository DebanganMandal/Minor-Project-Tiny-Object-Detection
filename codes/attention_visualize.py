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
# backbone_out = model.backbone(nested_input)

# print(model.backbone[0].body)

# # backbone_out is a list: [features, positional embeddings]
# features, pos_embeddings = backbone_out

# # features: list of feature maps at different scales
# print(f"Number of feature maps: {len(features)}")

# for idx, feat in enumerate(features):
#     print(f"Feature {idx} shape: {feat.shape}")

# === 3. Hook for cross-attention ===
attention_maps = {}

def cross_attn_hook(module, input, output):
    attn_weights = output[1]   # MSDeformAttn returns (attn_output, attn_weights)
    attention_maps['cross_attn'] = attn_weights.detach().cpu()

# Attach hook to last decoder layer cross-attention
cross_attn_layer = model.transformer.decoder.layers[-1].cross_attn
hook = cross_attn_layer.register_forward_hook(cross_attn_hook)

# === 4. Forward Pass ===
# Backbone
features, pos_embeddings = model.backbone(nested_input)

# Decompose features
srcs = []
masks = []
for l, feat in enumerate(features):
    src, mask = feat.decompose()
    srcs.append(model.input_proj[l](src))
    masks.append(mask)
    assert mask is not None

# Transformer
# srcs: list of features at different scales
# masks: corresponding masks
# poss: positional embeddings
outputs = model.transformer(srcs, masks, pos_embeddings)

# === 5. Attention is now stored inside attention_maps['cross_attn'] ===

# Unhook after forward
hook.remove()

# === 6. Check shape ===
print("Attention map shape:", attention_maps['cross_attn'].shape)


