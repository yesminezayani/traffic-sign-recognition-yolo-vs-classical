# Approach 1 – Deep Learning (YOLOv8)

## Overview
This approach uses Deep Learning to detect and recognize traffic signs using YOLOv8s.

## Dataset
- Dataset: GTSDB
- Number of classes: 43
- Train/validation split: 80% / 20%

## Model
- YOLOv8s
- Image size: 960
- Training: 100 epochs
- Confidence threshold: 0.3

## Main functionalities
- Traffic sign detection and classification
- Temporal tracking
- Majority voting over 7 frames
- Speed limit recognition
- Overspeed visual and audio alerts

## Evaluation
The implementation evaluates:
- Precision
- Recall
- F1-score
- mAP50 and mAP50-95
- FPS and inference latency
- Model complexity

## Files
- `notebooks/traffic_sign_yolo.ipynb`: Google Colab notebook.
- `src/yolo.py`: Python implementation.

## Execution
The notebook is designed to run in Google Colab with Google Drive and GPU support.
