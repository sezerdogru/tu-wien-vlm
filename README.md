# Multimodal Kitchen Object Detection & Segmentation Pipeline (YOLOv8 + SAM + VLM)

An end-to-end computer vision pipeline developed during my research exchange semester at **TU Wien** (Vision for Robotics / ACIN context). This project combines real-time object detection, zero-shot segmentation, and visual question answering (VQA) for fine-grained scene understanding.

## Architecture & Pipeline
1. **Object Detection (`yolo+sam.py`):** Uses **YOLOv8** to detect and localize target objects with bounding boxes.
2. **Zero-Shot Segmentation (`sam.py`):** Feeds detected bounding boxes as prompts into **Segment Anything Model (SAM)** to extract pixel-accurate object masks.
3. **Visual Reasoning (`vqa.py`):** Queries a **Vision-Language Model (VLM)** to reason about object attributes, states, and spatial relationships.
4. **Execution Entrypoint (`run.py`):** Orchestrates the full inference pipeline across image inputs.

## Tech Stack
- **Frameworks:** PyTorch, Ultralytics (YOLOv8), Meta SAM
- **Vision-Language:** VQA / Multimodal Transformers
- **Language:** Python

## Usage
```bash
pip install -r requirements.txt
python run.py
```
