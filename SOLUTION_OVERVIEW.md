# 🌊 UAV Flood Detection AI — Complete Solution Overview

> **One document to understand everything**: problem, approach, models, datasets, architecture, training, evaluation, and references.

---

## 📋 Table of Contents

1. [The Problem We're Solving](#1-the-problem-were-solving)
2. [Our Solution at a Glance](#2-our-solution-at-a-glance)
3. [System Architecture](#3-system-architecture)
4. [Datasets Used](#4-datasets-used)
5. [Stage-by-Stage Model Breakdown](#5-stage-by-stage-model-breakdown)
   - [Stage 1 — Mask R-CNN Baseline](#stage-1--mask-r-cnn-baseline)
   - [Stage 2 — Hybrid CNN + ViT Backbone](#stage-2--hybrid-cnn--vit-backbone)
   - [Stage 3 — Water-Aware Attention](#stage-3--water-aware-attention)
   - [Stage 4 — Object Token Decoder (DETR-style)](#stage-4--object-token-decoder-detr-style)
   - [Stage 5 — Graph Neural Network Refinement](#stage-5--graph-neural-network-refinement)
   - [Stage 6 — Multi-Task Heads & Joint Loss](#stage-6--multi-task-heads--joint-loss)
6. [Loss Functions Explained](#6-loss-functions-explained)
7. [Evaluation Metrics](#7-evaluation-metrics)
8. [Technology Stack](#8-technology-stack)
9. [Research Papers & References](#9-research-papers--references)
10. [Project Status](#10-project-status)

---

## 1. The Problem We're Solving

When a flood strikes, emergency responders face a critical question:

> *"Which buildings collapsed? Which roads are still navigable? How deep is the water in each area?"*

Traditional satellite imagery analysis is slow, requires expert operators, and doesn't scale. UAV (drone) footage offers high-resolution, real-time views — but manually analyzing hundreds of images per disaster zone is impractical.

**Our system automates this entire pipeline.** Given drone imagery of a flooded area, our model:

| Task | Output |
|------|--------|
| 🏠 **Object Detection** | Identifies every building, vehicle, road, debris pile, and water body |
| 🎭 **Instance Segmentation** | Draws pixel-perfect masks around each detected object |
| 💥 **Damage Severity** | Classifies each structure from 0 (undamaged) to 3 (destroyed) |
| 💧 **Submerged Area %** | Estimates what fraction of each object is underwater |
| 🚗 **Road Accessibility** | Scores each road segment from 0 (blocked) to 1 (fully clear) |

This replaces hours of expert manual analysis with sub-second automated inference.

---

## 2. Our Solution at a Glance

We designed a **6-stage progressive deep learning pipeline** that starts from a proven baseline and incrementally adds domain-specific components. Each stage is independently trainable, making the system modular and research-friendly.

```
Input: UAV Drone Image (RGB)
         │
         ▼
  ┌─────────────────┐
  │  Hybrid Backbone │  ← ResNet-50 FPN + ViT-Base fused with cross-attention
  └────────┬────────┘
           │ Multi-scale feature maps {P3, P4, P5, P6}
           ▼
  ┌─────────────────────────┐
  │  Water-Aware Attention  │  ← Domain-specific flood-focused attention
  └────────────┬────────────┘
               │
               ▼
  ┌──────────────────────────┐
  │  DETR-style Token Decoder │  ← 100 learnable object queries
  └────────────┬─────────────┘
               │
               ▼
  ┌──────────────────────────────────────────┐
  │          Multi-Task Prediction Heads     │
  │  Class Labels  │  Bounding Boxes        │
  │  Instance Masks│  Damage Severity       │
  │  Submerged %   │  Road Accessibility    │
  └───────────────────────────┬─────────────┘
                               │
                               ▼
  ┌──────────────────────────────────────┐
  │  Graph Neural Network (GAT) Refiner  │  ← Relationships between objects
  └──────────────────────────────────────┘
               │
               ▼
Output: Per-instance predictions with damage assessment
```

### Why a Progressive 6-Stage Approach?

Training the entire architecture end-to-end from scratch would be extremely unstable. By building iteratively:
- Each stage provides a warm-start for the next
- We can validate each component in isolation
- Failed stages can be debugged without touching the rest
- Research ablations are clean and meaningful

---

## 3. System Architecture

### Detected Object Classes

| Class ID | Object | Why It Matters |
|----------|--------|----------------|
| `0` | 🏠 Building | Primary damage assessment target |
| `1` | 🚗 Vehicle | Human presence indicator, rescue priority |
| `2` | 🛣️ Road | Logistics route for aid delivery |
| `3` | 🪨 Debris | Flood extent and hazard mapping |
| `4` | 💧 Water | Flood extent and depth proxy |

### Model Hyperparameters (Stage 6 — Final)

| Parameter | Value |
|-----------|-------|
| Feature dimension (`d_model`) | 256 |
| Object queries | 100 |
| Transformer decoder layers | 6 |
| Attention heads | 8 |
| GNN layers | 2 |
| GNN type | GAT (Graph Attention Network) |
| Damage severity classes | 4 (0 = None, 1 = Minor, 2 = Major, 3 = Destroyed) |
| Batch size | 2 |
| Learning rate | 2e-5 |
| Training iterations | 60,000 |

---

## 4. Datasets Used

### Primary Dataset: Custom Flood UAV Dataset (COCO Format)

Our primary training data is organized in **COCO annotation format** with custom extended fields specific to our tasks.

```
data/
├── train/
│   ├── images/           ← UAV RGB frames
│   └── annotations.json  ← COCO + custom fields
├── val/
│   ├── images/
│   └── annotations.json
└── test/
    ├── images/
    └── annotations.json
```

#### Extended Annotation Schema
Each instance annotation includes our custom flood-specific fields in addition to standard COCO fields:

```json
{
  "id": 1,
  "image_id": 1,
  "category_id": 0,
  "segmentation": [[x1, y1, x2, y2, ...]],
  "bbox": [x, y, width, height],
  "area": 2500,

  "damage_severity": 2,
  "submerged_area_percentage": 0.65,
  "road_accessibility_score": 0.3
}
```

### Public Datasets for Reference / Pre-training

| Dataset | Description | Link |
|---------|-------------|------|
| **FloodNet** | UAV flood imagery from Hurricane Harvey (2017), with segmentation annotations for 10 classes | [FloodNet Challenge](https://github.com/BinaLab/FloodNet-Challenge-EARTHVISION2021) |
| **COCO 2017** | 118K images, used for Mask R-CNN & ViT backbone pre-training | [cocodataset.org](https://cocodataset.org) |
| **xBD (xView2)** | 22,000 pre/post-disaster satellite images with building damage levels | [xview2.org](https://xview2.org) |
| **Aerial Image Labeling (AIL)** | Aerial semantic segmentation for roads, buildings, vegetation | [ISPRS Vaihingen](https://www.isprs.org/education/benchmarks/UrbanSemLab/) |
| **SEN12-FLOOD** | Sentinel-1 SAR + Sentinel-2 optical flood dataset | [IEEE GRSS](https://github.com/sen12flood) |
| **DroneDeploy** | 400+ km² of aerial imagery for segmentation benchmarking | [DroneDeploy Dataset](https://github.com/dronedeploy/dd-ml-segmentation-benchmark) |

> **Note**: The backbone models (ResNet-50 and ViT-Base) are initialized with ImageNet + COCO pretrained weights via PyTorch `torchvision` and `timm` libraries respectively.

---

## 5. Stage-by-Stage Model Breakdown

---

### Stage 1 — Mask R-CNN Baseline

**File**: `models/baseline/mask_rcnn.py`  
**Config**: `configs/stage1_baseline.yaml`  
**Train**: `python train.py --config configs/stage1_baseline.yaml`

#### What it is
Mask R-CNN is a two-stage instance segmentation framework introduced by He et al. (2017). It extends Faster R-CNN by adding a mask prediction branch in parallel with the existing classification and bounding box regression branches.

#### How it works
1. **Backbone**: ResNet-50 extracts hierarchical features
2. **FPN (Feature Pyramid Network)**: Builds multi-scale feature maps (P2–P6) to handle objects at different sizes
3. **Region Proposal Network (RPN)**: Proposes candidate object regions (anchors)
4. **RoI Align**: Precisely extracts fixed-size features from each proposal region
5. **Prediction Heads**: Three parallel branches predict class, bounding box, and segmentation mask

#### Why we use it
- Strong pretrained weights on COCO (high transfer learning capability)
- Well-understood behavior — excellent as a sanity check baseline
- Provides performance benchmarks that our advanced stages must surpass
- Detectron2 integration makes configuration straightforward

#### Key Setting
```yaml
MODEL:
  MASK_RCNN_CONFIG: "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
  NUM_CLASSES: 5
  ROI_HEADS:
    SCORE_THRESH_TEST: 0.5
```

**📖 Paper**: [Mask R-CNN (He et al., 2017)](https://arxiv.org/abs/1703.06870)

---

### Stage 2 — Hybrid CNN + ViT Backbone

**Files**: `models/backbone/hybrid_backbone.py`, `cnn_branch.py`, `vit_branch.py`, `attention_fusion.py`  
**Config**: `configs/stage2_hybrid.yaml`

#### The Core Insight
CNNs and Vision Transformers have complementary strengths:
- **CNNs** (ResNet-50 + FPN): Excel at capturing **local textures, edges, spatial hierarchies** — great for detecting fine structural damage
- **ViT** (Vision Transformer): Captures **global context and long-range relationships** — crucial for understanding which areas are inter-connected by water flow or road networks

Running both in parallel and fusing their outputs gives us a feature representation stronger than either alone.

#### CNN Branch (`cnn_branch.py`)
- **Backbone**: ResNet-50 (pretrained on ImageNet)
- **Neck**: Feature Pyramid Network (FPN) producing multi-scale output maps: `{P3, P4, P5, P6}`
- **Output channels**: 256 at all scales

#### ViT Branch (`vit_branch.py`)
- **Model**: `vit_base_patch16_224` from the `timm` library
- **Patch size**: 16×16 pixels
- **Embedding dim**: 768 → projected to 256
- The image is resized to 224×224 for ViT processing, then the outputs are projected into FPN-compatible spatial maps

#### Attention Fusion (`attention_fusion.py`)
This is the key innovation of Stage 2. At **each FPN scale** independently:

1. **CNN features** (local context) act as **Queries**
2. **ViT features** (global context) act as **Keys** and **Values**
3. **Cross-attention** (`nn.MultiheadAttention`) allows CNN tokens to "ask" ViT tokens for relevant global context
4. A **learnable gate** (`Conv2d` → Sigmoid) blends the cross-attended feature with the raw ViT output:

```
gate = σ(Conv1x1([attn_output, vit_feat]))
fused = gate × attn_output + (1 - gate) × vit_feat
```

This is applied to all 4 FPN scales: `P3`, `P4`, `P5`, `P6`.

**📖 Papers**:
- [An Image is Worth 16×16 Words: ViT (Dosovitskiy et al., 2020)](https://arxiv.org/abs/2010.11929)
- [Feature Pyramid Networks (Lin et al., 2017)](https://arxiv.org/abs/1612.03144)
- [ResNet (He et al., 2015)](https://arxiv.org/abs/1512.03385)

---

### Stage 3 — Water-Aware Attention

**File**: `models/modules/water_attention.py`  
**Config**: `configs/stage3_water_attn.yaml`

#### The Problem It Solves
Generic attention modules treat all spatial regions equally. But in flood analysis, **proximity to water** is the single most important contextual cue for predicting damage. A building adjacent to a flooded road is much more likely to be damaged than an identical building far from the water.

#### What It Does
The Water-Aware Attention module is a **spatial attention mechanism** applied on top of the FPN features. It learns to:
1. Identify regions that are likely water/flood (based on feature statistics)
2. Modulate the feature maps of nearby objects — boosting their damage-related feature activations
3. Create a "water proximity heatmap" that propagates contextual signals to neighboring structural elements

This forces the downstream detection and damage heads to implicitly incorporate flood proximity information without being explicitly given water masks.

#### Architecture
- Applied independently at each FPN level (P3–P6)
- Uses a lightweight `conv → norm → activation → conv → sigmoid` spatial attention path
- Output is an element-wise attention map multiplied onto the feature maps: `feat * attention_map + feat` (residual)

**📖 Papers**:
- [CBAM: Convolutional Block Attention Module (Woo et al., 2018)](https://arxiv.org/abs/1807.06521)
- [Attention U-Net (Oktay et al., 2018)](https://arxiv.org/abs/1804.03999)

---

### Stage 4 — Object Token Decoder (DETR-style)

**Files**: `models/decoder/object_token_decoder.py`, `models/decoder/query_head.py`  
**Config**: `configs/stage4_decoder.yaml`

#### Moving Beyond Anchor Boxes
Traditional detectors (including Stage 1 Mask R-CNN) rely on **anchor boxes** — pre-defined bounding box shapes that are refined during training. These require careful tuning of anchor aspect ratios, sizes, and Non-Maximum Suppression (NMS) thresholds.

DETR (Detection Transformer) eliminates all of this with a clean, end-to-end formulation.

#### How the Decoder Works
1. **Learnable Object Queries**: 100 learnable embeddings (shape `[100, 256]`) that act as "slots" — each query will learn to attend to a specific object
2. **Transformer Decoder**: 6 layers of cross-attention between queries and flattened FPN feature maps
   - *Self-attention*: Queries communicate with each other (prevents duplicate detections)
   - *Cross-attention*: Each query attends to all spatial positions in the FPN maps to "find" its object
3. **Hungarian Matching**: During training, query predictions are matched to ground-truth objects using the optimal one-to-one Hungarian assignment algorithm
4. **Query Head** (`query_head.py`): Three parallel MLPs predict:
   - **Class logits**: `(B, 100, num_classes+1)` — the +1 is a "no object" background class
   - **Bounding box**: `(B, 100, 4)` — normalized `(cx, cy, w, h)` format
   - **Mask logits**: `(B, 100, Hp, Wp)` — pixel-level mask at P3 resolution

#### Why This Is Powerful for Flood Detection
- Each query can specialize in a particular object type or damage pattern over training
- The global receptive field of cross-attention naturally handles large flooded areas
- No NMS post-processing — outputs are directly usable

**📖 Papers**:
- [DETR: End-to-End Object Detection with Transformers (Carion et al., 2020)](https://arxiv.org/abs/2005.12872)
- [Mask2Former (Cheng et al., 2021)](https://arxiv.org/abs/2112.01527)
- [DAB-DETR (Liu et al., 2022)](https://arxiv.org/abs/2201.12329)

---

### Stage 5 — Graph Neural Network Refinement

**Files**: `models/graph/damage_gnn.py`, `models/graph/graph_builder.py`  
**Config**: `configs/stage5_graph.yaml`

#### The Spatial Context Problem
Consider a scenario where the model detects 12 buildings and 3 roads in a flooded image. The damage predictions from Stage 4 are made **independently per query** — each object is assessed in isolation with no knowledge of its neighbors.

But in reality, damage is spatially correlated:
- Buildings on a flooded street are likely all damaged
- A road adjacent to a destroyed bridge is probably impassable
- Debris clusters indicate extreme local damage

Stage 5 adds a **Graph Neural Network** to model these inter-object relationships.

#### Graph Construction (`graph_builder.py`)
After Stage 4 detects objects, we build a **proximity graph**:
- **Nodes**: Each detected object instance (represented by its query embedding)
- **Edges**: Drawn between any two objects whose bounding boxes are within a `proximity_thresh` distance (default: 64 pixels)
- **Node Features**: The 256-dim query embeddings from the DETR decoder

#### GNN Refinement (`damage_gnn.py`)
We support three GNN variants (configurable):

| GNN Type | Mechanism | Best For |
|----------|-----------|----------|
| **GAT** (default) | Graph Attention — each neighbor is weighted by learned attention | Variable-density scenes |
| **GCN** | Graph Convolution — uniform neighborhood aggregation | Dense, uniform scenes |
| **GraphSAGE** | Sampled neighborhood aggregation | Large graphs, scalability |

**Architecture**:
```
Node Features (256-dim query embeddings)
    + Current damage prediction (1 scalar, normalized)
    + Current submerged % prediction (1 scalar)
    + Current accessibility prediction (1 scalar)
         │
         ▼ Linear Projection → 256-dim
         │
    2× GAT Layers (with LayerNorm + Dropout)
         │
         ▼
    Residual Correction Heads:
      damage_delta    → (N, 4)  logit correction
      subm_delta      → (N, 1)  clamped to ±0.3
      acc_delta       → (N, 1)  clamped to ±0.3
         │
         ▼
    damage_refined = damage_raw + damage_delta
    submerged_ref  = clip(submerged_raw + subm_delta, 0, 1)
    access_ref     = clip(access_raw + acc_delta, 0, 1)
```

The GNN is initialized with **near-zero output weights**, ensuring it starts as an identity function and gradually learns to make useful refinements.

**📖 Papers**:
- [Graph Attention Networks — GAT (Veličković et al., 2017)](https://arxiv.org/abs/1710.10903)
- [Semi-supervised Classification with GCN (Kipf & Welling, 2016)](https://arxiv.org/abs/1609.02907)
- [Inductive Representation Learning with GraphSAGE (Hamilton et al., 2017)](https://arxiv.org/abs/1706.02216)
- [PyTorch Geometric (Fey & Lenssen, 2019)](https://arxiv.org/abs/1903.02428)

---

### Stage 6 — Multi-Task Heads & Joint Loss

**Files**: `models/heads/damage_head.py`, `models/loss.py`  
**Config**: `configs/stage6_multitask.yaml`

#### Three Parallel Prediction Heads
All three heads operate on the **per-query embeddings** (`B × 100 × 256`) from the DETR decoder:

**1. DamageHead** — Classifies structural damage severity
```
Linear(256→128) → LayerNorm → GELU → Dropout(0.1)
  → Linear(128→64) → GELU → Linear(64→4)
Output: Severity class 0 (none), 1 (minor), 2 (major), 3 (destroyed)
```

**2. SubmergedHead** — Estimates water inundation percentage
```
Linear(256→128) → LayerNorm → GELU → Dropout(0.1)
  → Linear(128→64) → GELU → Linear(64→1) → Sigmoid
Output: Float in [0, 1] — fraction of object submerged
```

**3. AccessibilityHead** — Predicts road passability score
```
Linear(256→128) → LayerNorm → GELU → Dropout(0.1)
  → Linear(128→64) → GELU → Linear(64→1) → Sigmoid
Output: Float in [0, 1] — road accessibility (1 = fully clear, 0 = blocked)
```

---

## 6. Loss Functions Explained

The final loss is a **weighted sum of 6 component losses**:

```
Total Loss = λ_seg   × L_seg
           + λ_bbox  × L_bbox
           + λ_class × L_class
           + λ_dmg   × L_damage
           + λ_subm  × L_submerged
           + λ_acc   × L_accessibility
```

### Default Loss Weights (Stage 6)

| Loss Component | Weight (λ) | Loss Type | Why This Weight |
|----------------|-----------|-----------|-----------------|
| `L_seg` — Segmentation | 2.0 | BCE + Dice | Masks need strong supervision |
| `L_bbox` — Bounding box | 5.0 | L1 + GIoU | Boxes need highest precision |
| `L_class` — Classification | 2.0 | Cross-Entropy | Equal importance as segmentation |
| `L_damage` — Damage severity | 1.0 | Cross-Entropy | Secondary task |
| `L_submerged` — Submersion % | 1.0 | Huber (δ=0.1) | Regression, outlier-robust |
| `L_accessibility` — Road score | 0.5 | Huber (δ=0.1) | Tertiary task |

### Key Loss Functions

**Dice Loss** (for masks):
```
Dice = 1 - (2 × |pred ∩ target|) / (|pred| + |target| + ε)
```
Better than pure BCE for imbalanced segmentation where background dominates.

**Generalized IoU Loss** (for boxes):
```
GIoU = IoU - (Area(enclosing_box) - Area(union)) / Area(enclosing_box)
```
Penalizes non-overlapping boxes more effectively than standard IoU.

**Huber Loss** (for regressions):
```
L_δ(y, ŷ) = { 0.5 × (y - ŷ)²        if |y - ŷ| < δ
             { δ × (|y - ŷ| - 0.5δ)  otherwise
```
Combines MSE (smooth for small errors) and MAE (robust to outliers) — ideal for submerged area % which can have annotation noise.

**Hungarian Matching**:
Before computing losses, we use the **Hungarian algorithm** (`scipy.optimize.linear_sum_assignment`) to find the optimal one-to-one assignment between the 100 predicted queries and ground-truth instances. This is the key mechanism that makes DETR-style training work.

**📖 Papers**:
- [GIoU Loss (Rezatofighi et al., 2019)](https://arxiv.org/abs/1902.09630)
- [Dice Loss for medical image segmentation (Milletari et al., 2016)](https://arxiv.org/abs/1606.04797)

---

## 7. Evaluation Metrics

```bash
python evaluate.py \
    --config configs/stage6_multitask.yaml \
    --weights output/stage6/model_final.pth \
    --split val
```

| Metric | What It Measures | Target |
|--------|-----------------|--------|
| **mAP@50** | Detection accuracy at IoU=0.50 | > 0.45 |
| **mAP@50:95** | Strict COCO-standard detection accuracy | > 0.30 |
| **Dice Coefficient** | Mask overlap quality (0-1, higher is better) | > 0.70 |
| **Boundary IoU** | Mask boundary precision — penalizes fuzzy edges | > 0.60 |
| **Severity MAE** | Mean absolute error on 0-3 damage scale | < 0.5 |
| **Submerged Area MAE** | Average error in submersion % estimate | < 0.10 |
| **Road Accessibility MAE** | Average error in road passability score | < 0.08 |

---

## 8. Technology Stack

| Category | Library / Framework | Version | Purpose |
|----------|--------------------|---------|----|
| **Core DL** | PyTorch | ≥ 2.0 | Model training and inference |
| **Detection Framework** | Detectron2 | latest | Stage 1 Mask R-CNN baseline |
| **ViT Models** | timm | ≥ 0.9.12 | Pre-trained ViT-Base backbone |
| **Graph Networks** | PyTorch Geometric | ≥ 2.3 | GAT/GCN/SAGE layers |
| **COCO Utilities** | pycocotools | ≥ 2.0.6 | Annotation parsing, mAP evaluation |
| **Augmentation** | albumentations | ≥ 1.3.1 | Training-time image augmentations |
| **Computer Vision** | OpenCV + scikit-image | ≥ 4.8, ≥ 0.21 | Image I/O, transforms |
| **Optimization** | scipy | ≥ 1.11 | Hungarian matching |
| **Visualization** | matplotlib | ≥ 3.7 | Plots, mask overlays |
| **Config Management** | PyYAML | ≥ 6.0 | Stage YAML configs |
| **Testing** | pytest | ≥ 7.4 | Automated smoke tests |
| **Notebooks** | Jupyter + ipywidgets | ≥ 1.0 | Interactive inference |

---

## 9. Research Papers & References

### Core Architecture Papers

| Paper | Authors | Year | Relevance |
|-------|---------|------|-----------|
| [Mask R-CNN](https://arxiv.org/abs/1703.06870) | He et al. | 2017 | Stage 1 baseline |
| [Feature Pyramid Networks](https://arxiv.org/abs/1612.03144) | Lin et al. | 2017 | Multi-scale features |
| [Deep Residual Learning (ResNet)](https://arxiv.org/abs/1512.03385) | He et al. | 2015 | CNN backbone |
| [An Image is Worth 16×16 Words (ViT)](https://arxiv.org/abs/2010.11929) | Dosovitskiy et al. | 2020 | Transformer backbone |
| [DETR: End-to-End Object Detection](https://arxiv.org/abs/2005.12872) | Carion et al. | 2020 | Object token decoder |
| [Mask2Former](https://arxiv.org/abs/2112.01527) | Cheng et al. | 2021 | Masked attention decoder |
| [Graph Attention Networks](https://arxiv.org/abs/1710.10903) | Veličković et al. | 2017 | GNN damage refinement |
| [Semi-supervised Classification with GCNs](https://arxiv.org/abs/1609.02907) | Kipf & Welling | 2016 | GCN variant |
| [GraphSAGE](https://arxiv.org/abs/1706.02216) | Hamilton et al. | 2017 | SAGE variant |

### Attention & Fusion Papers

| Paper | Authors | Year | Relevance |
|-------|---------|------|-----------|
| [CBAM: Convolutional Block Attention Module](https://arxiv.org/abs/1807.06521) | Woo et al. | 2018 | Water-aware attention design |
| [Attention Is All You Need](https://arxiv.org/abs/1706.03762) | Vaswani et al. | 2017 | Multi-head cross-attention |
| [Swin Transformer](https://arxiv.org/abs/2103.14030) | Liu et al. | 2021 | Hierarchical Vision Transformer |
| [DAB-DETR](https://arxiv.org/abs/2201.12329) | Liu et al. | 2022 | Anchor-free DETR improvements |

### Loss Functions & Optimization

| Paper | Authors | Year | Relevance |
|-------|---------|------|-----------|
| [Generalized Intersection over Union Loss](https://arxiv.org/abs/1902.09630) | Rezatofighi et al. | 2019 | Bounding box regression |
| [V-Net: Dice Loss](https://arxiv.org/abs/1606.04797) | Milletari et al. | 2016 | Mask segmentation loss |
| [Focal Loss for Dense Object Detection (RetinaNet)](https://arxiv.org/abs/1708.02002) | Lin et al. | 2017 | Class imbalance handling |

### Disaster & Flood Remote Sensing Papers

| Paper | Authors | Year | Relevance |
|-------|---------|------|-----------|
| [FloodNet: A High-resolution Aerial Imagery Dataset](https://arxiv.org/abs/2012.02951) | Rahnemoonfar et al. | 2021 | Flood UAV dataset |
| [xView2: Generalized Building Damage Assessment](https://arxiv.org/abs/1911.09296) | Gupta et al. | 2019 | Building damage reference |
| [Damage Assessment from Aerial Imagery](https://arxiv.org/abs/2011.09577) | Zheng et al. | 2021 | Domain-specific detection |
| [Deep Learning for Flood Mapping from SAR](https://www.sciencedirect.com/science/article/pii/S0924271619302904) | Bonafilia et al. | 2020 | Flood detection survey |
| [Semantic Segmentation of UAV Imagery for Disaster Response](https://arxiv.org/abs/2104.00593) | Chen et al. | 2021 | UAV-specific segmentation |

### Frameworks & Libraries

| Reference | Description |
|-----------|-------------|
| [Detectron2 (Wu et al., 2019)](https://github.com/facebookresearch/detectron2) | Facebook Research detection framework |
| [PyTorch Geometric (Fey & Lenssen, 2019)](https://arxiv.org/abs/1903.02428) | Graph neural network library |
| [timm (Wightman, 2019)](https://github.com/huggingface/pytorch-image-models) | PyTorch Image Models (ViT pre-training) |
| [Albumentations (Buslaev et al., 2020)](https://arxiv.org/abs/1809.06839) | Fast image augmentation library |
| [pycocotools](https://github.com/cocodataset/cocoapi) | COCO annotation and evaluation API |

---

## 10. Project Status

### ✅ Completed

- [x] Full 6-stage architecture implemented in PyTorch
- [x] Custom COCO dataset loader with flood-specific fields (`data/dataset.py`)
- [x] Training pipeline for Stage 1 (`train.py`) and Stages 2–6 (`train_full.py`)
- [x] Comprehensive evaluation script with all metrics (`evaluate.py`)
- [x] Visualization utilities for mask overlays and damage heatmaps (`visualize.py`)
- [x] Interactive Jupyter inference notebook (`inference.ipynb`)
- [x] All stage YAML configs (`configs/stage1_baseline.yaml` → `stage6_multitask.yaml`)
- [x] Automated smoke tests (`tests/`)

### 🔄 In Progress / Next Steps

- [ ] Prepare dataset with custom COCO format annotations (including `damage_severity`, `submerged_area_percentage`, `road_accessibility_score`)
- [ ] Run Stage 1 baseline training and validate loss convergence
- [ ] Sequential training: Stage 1 → 2 → 3 → 4 → 5 → 6
- [ ] Evaluate on held-out test set with all 7 metrics
- [ ] Hyperparameter tuning (loss weights, learning rate schedule)
- [ ] Model export for deployment (ONNX / TorchScript)

### Quick Start

```bash
# Install
git clone <your-repo-url>
cd Flood_Detection_AI
pip install -r requirements.txt
pip install 'git+https://github.com/facebookresearch/detectron2.git'
pip install -e .

# Train (progressive stages)
python train.py --config configs/stage1_baseline.yaml
python train_full.py --config configs/stage2_hybrid.yaml --stage 2
python train_full.py --config configs/stage3_water_attn.yaml --stage 3
python train_full.py --config configs/stage4_decoder.yaml --stage 4
python train_full.py --config configs/stage5_graph.yaml --stage 5
python train_full.py --config configs/stage6_multitask.yaml --stage 6

# Evaluate
python evaluate.py --config configs/stage6_multitask.yaml \
                   --weights output/stage6/model_final.pth \
                   --split val

# Visualize
python visualize.py --config configs/stage6_multitask.yaml \
                    --weights output/stage6/model_final.pth \
                    --image path/to/uav_image.jpg \
                    --output output/viz/
```

---

<div align="center">

**Built with 🧠 PyTorch · 🔍 Detectron2 · 🕸️ PyTorch Geometric · 🤗 timm**

*Automating flood damage assessment to help save lives faster.*

</div>
