# Locating Undetected Objects in Multi-View Kitchen Scenes with YOLOv8-M, SAM, and VLM Analysis

This repository contains the implementation and experimental evaluation for my research project conducted at the **Computational Engineering Dept., TU Wien (Vienna, Austria)**. 

The project addresses object detection, zero-shot segmentation, and visual question-answering (VQA) challenges in cluttered, multi-view indoor kitchen scenes—specifically targeting small, occluded, or visually similar objects where standard pretrained detectors fail.

📄 **Full Research Paper:** [TU_Wien_YOLOv8_VLM_Paper.pdf](https://drive.google.com/file/d/16_5IkKYJG_8z0vlKzZykUL947hk3Hz4L/view)

---

## 📌 Overview & Pipeline Architecture

The repository integrates custom object detection, prompt-based segmentation, and Vision-Language Model (VLM) reasoning:

1. **Custom Object Detection (`yolo+sam.py`):** Evaluates pretrained YOLOv8 variants (Nano, Small, Medium) against a custom-trained **YOLOv8-M ("My YOLO")** model trained on an annotated 45-image multi-view kitchen dataset across 5 train/validation/test splits.
2. **Zero-Shot Segmentation (`sam.py`):** Uses detected bounding boxes to generate fine-grained segmentation masks via **Segment Anything Model (SAM)**.
3. **VLM Spatial & Counting Analysis (`vqa.py`):** Queries a Vision-Language Model with structured prompts (*"How many objects on the image?"* and *"What are their locations?"*) to benchmark multimodal reasoning against object detectors.
4. **Main Pipeline (`run.py`):** Runs end-to-end inference and evaluation across test scenes.

---

## 📊 Key Experimental Results

### 1. Pretrained YOLOv8-M vs. Custom-Trained "My YOLO"
Pretrained YOLOv8-M struggled with domain-specific occlusions (e.g., a spoon inside a cup) and background blending (e.g., stainless steel sink). Custom training on the multi-view dataset significantly improved detection accuracy:

| Metric / Object Class | Pretrained YOLOv8-M | Custom My YOLO (YOLOv8-M) | Key Challenge Addressed |
| :--- | :---: | :---: | :--- |
| **Overall mAP@50 (12 classes)** | `0.712` | **`0.821`** | Multi-view variance & domain shift |
| **Cup (F1 Score)** | `0.000` | **`1.000`** | Occlusion caused by spoon inside |
| **Sink (F1 Score)** | `0.000` | **`0.972`** | Low contrast / blended background |
| **Spoon (F1 Score)** | `0.000` | **`0.907`** | Small object size & partial occlusion |
| **Pan / Pot (F1 Score)** | `0.000` | **`0.654` / `0.618`** | Visual similarity to kettle |

### 2. Vision-Language Model (VLM) Scene Reasoning Benchmark
VLM counting and localization performance was evaluated across varying scene densities (3, 6, and 12+ objects):

| Scene Complexity | Ground Truth Objects | VLM Predicted | Correctly Identified | Precision | Recall | Observed Failure Modes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Scene 3 (Low Density)** | 5 | 6 | 4 | `0.67` | `0.67` | Object hallucination (*liquid gel, cup*) |
| **Scene 6 (Medium Density)** | 10 | 7 | 7 | `1.00` | `0.70` | Missed small/occluded items (*knife, tap*) |
| **Scene 12 (High Density)** | 14 | 8 | 7 | `0.88` | `0.50` | Recall drop & hallucination (*kitchen towels*) |

**Takeaway:** While VLM reasoning matches custom object detectors in sparse scenes (3–6 objects), high-density scenes (12+ objects) cause significant recall degradation and object hallucinations, demonstrating the necessity of combining fine-tuned detectors with multimodal models.

---

## 🛠️ Tech Stack
- **Object Detection:** Ultralytics YOLOv8 (`YOLOv8-N`, `YOLOv8-S`, `YOLOv8-M`)
- **Segmentation:** Segment Anything Model (SAM)
- **Multimodal / VLM:** Vision-Language Question Answering (`vqa.py`)
- **Environment:** Python, PyTorch, OpenCV

## 🚀 Quick Start
```bash
git clone https://github.com/sezerdogru/tu-wien-vlm.git
cd tu-wien-vlm

pip install ultralytics torch torchvision opencv-python

python run.py
```

## 👤 Author
**Sezer Doğru**  
MSc in Computer Science (University of Pannonia) | Exchange Researcher (TU Wien)
