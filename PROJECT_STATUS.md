# Flood Detection AI - Project Status

## Problem Statement
The goal of this project is to create an advanced computer vision pipeline to automate flood damage assessment using UAV (drone) imagery. Specifically, the system aims to:
- Perform instance segmentation to identify and delineate critical objects across 5 classes: **Building**, **Vehicle**, **Road**, **Debris**, and **Water**.
- Predict the flood damage severity for individual structures and regions.
- Estimate the submerged area percentage to gauge flood impact.
- Evaluate road accessibility to calculate navigable routes for disaster response and recovery efforts.

## Approach We Have Used
We have implemented a robust, modular 6-stage deep learning architecture that combines state-of-the-art vision models built using PyTorch and Detectron2:

1. **Stage 1 (Baseline)**: A foundational standard instance segmentation using Mask R-CNN.
2. **Stage 2 (Hybrid CNN + ViT Backbone)**: Combines a ResNet FPN (Feature Pyramid Network) with a Vision Transformer (ViT-Base) using Attention Fusion, extracting robust hierarchical features (local textures via CNN, global context via ViT).
3. **Stage 3 (Water-Aware Attention)**: A specialized spatial module that forces the network to correlate structural elements directly with water proximity and flooding patterns.
4. **Stage 4 (Object Token Decoder)**: Adopts a DETR-style (Detection Transformer) approach utilizing learnable object queries for end-to-end instance prediction without classical anchor boxes.
5. **Stage 5 (Graph Damage Refinement)**: Leverages Graph Neural Networks (GNNs) to model the spatial and contextual relationships among detected objects (e.g., a road connected to a heavily flooded area), refining damage and severity assessments.
6. **Stage 6 (Multi-Task Heads)**: The conclusive output layer designed to simultaneously predict:
   - Instance masks and class labels.
   - Damage severity score.
   - Submerged area percentage.
   - Road accessibility score.

## Current Phase
**Phase: Development Complete & Ready for Baseline Training**

- **Codebase Status**: The core architecture (backbones, attention mechanisms, graph refinement, decoder) and all the surrounding pipelines (`train.py`, `train_full.py`, `evaluate.py`, `visualize.py`) have been fully coded.
- **Execution State**: The directory structure is properly set up, and the output directories (e.g., `output/stage1/`) have been initialized. However, the model weights have not been generated yet, which indicates the training sequence hasn't successfully run.
- **Immediate Next Steps**: 
  1. Finalize the dataset preparation, ensuring annotations conform to the required custom COCO format (including `damage_severity`, `submerged_area_percentage`, etc.) inside the `data/` directory.
  2. Initiate the baseline run for Stage 1 using `configs/stage1_baseline.yaml`.
  3. Validate gradients, loss behavior, and proceed with training the subsequent architectural stages (Stages 2 through 6).
