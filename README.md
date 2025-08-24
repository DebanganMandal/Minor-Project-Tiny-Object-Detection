# Tiny Object Detection in Drone Images 🚁📦

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)  
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-red.svg)](https://pytorch.org/)  
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)  
[![Dataset](https://img.shields.io/badge/Datasets-VisDrone%202019%20|%20AI--TOD%20v2-orange)](#-datasets)

---

## 🔍 Overview
This project explores **tiny object detection in aerial drone imagery** using a **transformer-based architecture (DQ-DETR)**.  
It introduces three key modules:
- **CCM** (Categorical Counting Module) → estimates object count.  
- **CGFE** (Counting-Guided Feature Enhancement) → improves spatial features.  
- **DQS** (Dynamic Query Selection) → adapts number & content of queries.  

📖 Detailed explanation available in the [Project Report](./Minor_Project_Report_2024JRB2065.pdf).  
🎥 Quick slides: [Presentation](./slides_merged.pdf).

---

## 📂 Datasets
- **VisDrone2019**: 14K+ images, 10 categories, avg. 41 objects/image.  
- **AI-TOD v2**: 28K images, 752K instances, 86% objects < 16px.  

---

## 📊 Results

| Model              | Dataset      | mAP@[0.50:0.95] | Small AP | Medium AP | Large AP |
|--------------------|-------------|-----------------|----------|-----------|----------|
| CNN Baseline (R50) | VisDrone19  | 0.218           | 0.140    | 0.315     | 0.488    |
| **DQ-DETR**        | AI-TOD v2   | **0.305**       | 0.309    | 0.368     | –        |
| **DQ-DETR**        | VisDrone19  | **0.305**       | 0.174    | 0.412     | –        |

---

## ⚙️ Installation

```bash
# clone repository
git clone https://github.com/<your-username>/tiny-object-detection-dq-detr.git
cd tiny-object-detection-dq-detr

# create env
conda create -n dq-detr python=3.10 -y
conda activate dq-detr

# install dependencies
pip install -r requirements.txt

## 🚀 Quick Start

# Training on VisDrone2019
python train.py --config configs/dq_detr_visdrone.yaml

# Evaluation
python evaluate.py --dataset visdrone --weights checkpoints/dq_detr.pth

# Visualize results
python visualize.py --input data/sample.jpg --weights checkpoints/dq_detr.pth

📎 Citation

@misc{mandal2025dqdetraerial,
  author = {Debangan Mandal},
  title = {Tiny Object Detection in Drone Images with DQ-DETR},
  year = {2025},
  institution = {IIT Delhi}
}


