# UAV Flood Damage Instance Segmentation Pipeline

A complete, modular deep learning pipeline for detecting flooded objects and predicting flood damage severity from UAV (drone) imagery. Built with PyTorch and Detectron2.

---

## Architecture Overview

```
UAV Image
    │
    ▼
┌───────────────────────────────┐
│  Hybrid CNN + ViT Backbone    │  Stage 2
│  ResNet-FPN ◄──► ViT-Base     │
│       └── Attention Fusion ──┘│
└──────────────┬────────────────┘
               │
    ┌──────────▼────────────┐
    │ Water-Aware Attention  │  Stage 3
    └──────────┬────────────┘
               │
    ┌──────────▼────────────┐
    │ Feature Pyramid (FPN)  │
    └──────────┬────────────┘
               │
    ┌──────────▼────────────┐
    │ Object Token Decoder   │  Stage 4 (DETR-style)
    │  N Learnable Queries   │
    └──────────┬────────────┘
               │
    ┌──────────▼────────────┐
    │ Graph Damage Refinement│  Stage 5 (GNN)
    └──────────┬────────────┘
               │
    ┌──────────▼────────────────────────────┐
    │  Multi-Task Heads                      │  Stage 6
    │  • Instance Masks   • Class Labels     │
    │  • Damage Severity  • Submerged Area   │
    │  • Road Accessibility                  │
    └───────────────────────────────────────┘
```

---

## Classes

| ID | Name       |
|----|------------|
| 0  | building   |
| 1  | vehicle    |
| 2  | road       |
| 3  | debris     |
| 4  | water      |

---

## Installation

```bash
# 1. Clone and enter project
git clone <your-repo-url>
cd Flood_Detection_AI

# 2. Install dependencies
pip install -r requirements.txt

# 3. Install Detectron2 (CUDA 11.8 / PyTorch 2.0 example)
pip install 'git+https://github.com/facebookresearch/detectron2.git'

# 4. Install package in editable mode
pip install -e .
```

---

## Dataset Preparation

Your COCO-format dataset should be organised as:

```
data/
├── train/
│   ├── images/
│   └── annotations.json
├── val/
│   ├── images/
│   └── annotations.json
└── test/
    ├── images/
    └── annotations.json
```

Each annotation must include extra fields per instance:

```json
{
  "id": 1,
  "image_id": 1,
  "category_id": 0,
  "segmentation": [...],
  "bbox": [...],
  "damage_severity": 2,
  "submerged_area_percentage": 0.65,
  "road_accessibility_score": 0.3
}
```

---

## Stage-wise Training

### Stage 1 — Baseline Mask R-CNN
```bash
python train.py --config configs/stage1_baseline.yaml
```

### Stage 2 — Hybrid CNN + ViT Backbone
```bash
python train_full.py --config configs/stage2_hybrid.yaml --stage 2
```

### Stage 3 — Water-Aware Attention
```bash
python train_full.py --config configs/stage3_water_attn.yaml --stage 3
```

### Stage 4 — Object Token Decoder
```bash
python train_full.py --config configs/stage4_decoder.yaml --stage 4
```

### Stage 5 — Graph Damage Refinement
```bash
python train_full.py --config configs/stage5_graph.yaml --stage 5
```

### Stage 6 — Full Multi-Task Model
```bash
python train_full.py --config configs/stage6_multitask.yaml --stage 6
```

---

## Evaluation

```bash
python evaluate.py \
    --config configs/stage6_multitask.yaml \
    --weights output/stage6/model_final.pth \
    --split val
```

Metrics computed:
- **mAP@50–95** (COCO standard)
- **Dice Coefficient** (mask quality)
- **Boundary IoU** (mask boundary accuracy)
- **Severity MAE** (damage classification error)
- **Submerged Area MAE** (regression error)

---

## Visualization

```bash
python visualize.py \
    --config configs/stage6_multitask.yaml \
    --weights output/stage6/model_final.pth \
    --image path/to/uav_image.jpg \
    --output output/viz/
```

---

## Inference Notebook

Open `inference.ipynb` in Jupyter or VS Code for interactive inference, mask overlay visualisation, and damage severity distribution plots.

---

## Running Tests

```bash
python -m pytest tests/ -v
```

---

## Project Structure

```
Flood_Detection_AI/
├── README.md
├── requirements.txt
├── setup.py
├── configs/               # YAML configuration files per stage
├── data/                  # Dataset loader, transforms, utilities
├── models/
│   ├── baseline/          # Stage 1: Mask R-CNN baseline
│   ├── backbone/          # Stage 2: Hybrid CNN + ViT backbone
│   ├── modules/           # Stage 3: Water-Aware Attention
│   ├── decoder/           # Stage 4: Object Token Decoder
│   ├── graph/             # Stage 5: GNN Damage Refinement
│   ├── heads/             # Stage 6: Multi-Task Heads
│   ├── loss.py            # Combined multi-task loss
│   └── flood_detection_model.py
├── train.py               # Stage 1 training script
├── train_full.py          # Stage 2–6 orchestrator
├── evaluate.py            # Metrics evaluation script
├── visualize.py           # Visualization utilities
├── inference.ipynb        # Interactive inference notebook
└── tests/                 # Pytest smoke tests
```

---

## Citation & References

- [Detectron2](https://github.com/facebookresearch/detectron2)
- [Mask2Former](https://arxiv.org/abs/2112.01527)
- [DETR](https://arxiv.org/abs/2005.12872)
- [ViT](https://arxiv.org/abs/2010.11929)
- [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/)
