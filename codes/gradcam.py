import torch
import cv2
import numpy as np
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
image_path = '../../visdrone/val2017/0000001_02999_d_0000005.jpg'  # Change to your image path
image_files = [f for f in os.listdir(val_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
# Load image
output_dir = './gradcam_outputs'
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

# Preprocessing
transform = T.Compose([
    T.Resize(800),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225])
])
image = Image.open(image_path).convert('RGB')
img_tensor = transform(image).unsqueeze(0).to(device)
H, W = img_tensor.shape[2], img_tensor.shape[3]

# ——— Hook to grab decoder outputs ———
features = {}
def hook_fn(module, input, output):
    hs = output[0]
    last = hs[-1]
    last.retain_grad()
    features['dec_out'] = last

# Register on the entire decoder (not on a single layer)
hook = model.transformer.decoder.register_forward_hook(hook_fn)

# ——— Forward pass ———
outputs = model(img_tensor)
logits = outputs['pred_logits']       # (1, num_queries, num_classes+1)
probs  = logits.softmax(-1)

# ——— Grad-CAM for “car” only ———
CLASS_ID = 4

model.zero_grad()
class_probs = probs[0, :, CLASS_ID]    # (num_queries,)
query_idx   = class_probs.argmax().item()

# backprop on the chosen query/class logit
target = logits[0, query_idx, CLASS_ID]
target.backward(retain_graph=True)

# pull out the hooked decoder output and its gradient
dec_out   = features['dec_out']            # (1, num_queries, d_model)
grad_out  = dec_out.grad                   # same shape

# select the one query vector
fmap      = dec_out[0, query_idx, :]       # (d_model,)
grads     = grad_out[0, query_idx, :]      # (d_model,)

# simple channel-weighting (Grad-CAM)
weights = grads.mean()                     # scalar
cam_scalar = (weights * fmap).sum()                   # (d_model,)

# now treat it as a single “spatial” map of size d_model → interpolate to image size
# cam = cam.unsqueeze(0).unsqueeze(0)        # (1,1,d_model)
# H, W = img_tensor.shape[2], img_tensor.shape[3]
# cam = torch.nn.functional.interpolate(cam, size=(H, W),
#                                       mode='bilinear',
#                                       align_corners=False)
# cam = cam.squeeze().cpu().numpy()

heatmap = np.ones((H, W)) * cam_scalar.detach().cpu().numpy()  # constant map

# 3. Normalize
heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
heatmap = np.uint8(255 * heatmap)
heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

# 4. Overlay on image
orig = cv2.cvtColor(np.array(image.resize((W, H))), cv2.COLOR_RGB2BGR)
overlay = (0.5 * orig + 0.5 * heatmap).astype(np.uint8)

# 5. Save
out_path = os.path.join(output_dir, f"gradcam_{CLASS_ID}.jpg")
cv2.imwrite(out_path, overlay)

print(f"Saved Car GradCAM → {out_path}")

# clean up
hook.remove()