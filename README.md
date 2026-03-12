# FaceForge CV

-> Detect faces and objects in images, then enhance their resolution using deep learning.

---

## Overview

FaceForge CV is a two-part computer vision project that combines object/face detection with AI-powered image super-resolution. It first locates faces and objects in images or video streams, then upscales low-resolution face crops to sharp, high-resolution output using a trained U-Net model.

---

## Notebooks

### 1. `object_detection.ipynb` — Detection Pipeline
Detects faces and objects using two approaches:

- **Haar Cascade (OpenCV)** — Classic face and eye detection on static images using `haarcascade_frontalface_default.xml` and `haarcascade_eye.xml`.
- **YOLOv8 (Ultralytics)** — General-purpose object detection on images and live webcam feeds, using the lightweight `yolov8n.pt` model.

**Key dependencies:** `opencv-python`, `ultralytics.`

---

### 2. `face_resolution_enhancement.ipynb` — Super-Resolution Pipeline
Upscales low-resolution (64×64) face images to high-resolution (256×256) using a custom U-Net model.

- **Architecture:** Encoder–bottleneck–decoder with skip connections, batch normalization, and dropout.
- **Dataset:** [CelebA](https://www.kaggle.com/datasets/jessicali9530/celeba-dataset) — large-scale face image dataset.
- **Training:** Adam optimizer, MAE loss, with epoch-level sample saving for visual progress tracking.
- **Output:** 4× upscaled face images with reconstructed fine detail.

**Key dependencies:** `tensorflow`, `keras`, `opencv-python`, `numpy`, `matplotlib.`

---

## Setup

```bash
pip install opencv-python ultralytics tensorflow keras numpy matplotlib
```

For object detection with YOLOv8:
```bash
pip install ultralytics
```

> **Note:** Both notebooks are designed to run on **Google Colab** (object detection) and **Kaggle** (super-resolution). Adjust file paths accordingly if running locally.

---

## Project Structure

```
├── object_detection.ipynb          # Face & object detection (Haar + YOLOv8)
├── face_resolution_enhancement.ipynb  # U-Net super-resolution model
└── README.md
```

---

## Results

| Stage | Input | Output |
|---|---|---|
| Detection | Raw image / video frame | Bounding boxes around faces & objects |
| Super-Resolution | 64×64 face crop | 256×256 enhanced face image |

---

## Potential Improvements

- Perceptual loss (VGG-based) for sharper textures
- GAN-based super-resolution (e.g., ESRGAN)
- End-to-end pipeline: detect → crop → enhance in a single pass
- Real-time webcam super-resolution
