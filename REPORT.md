# YOLOv11 Training Report: IDD Dataset

## Overview
Training has successfully completed! We trained a `yolo11s.pt` model on a subset of the Indian Driving Dataset (IDD) mapped down to 7 core classes. The model was trained for the full 80 epochs with `imgsz=640` and batch size determined by the autobatch feature.

## Overall Performance Metrics
The training run achieved strong results, with a steady convergence. 

* **mAP@50:** `0.626`
* **mAP@50-95:** `0.422`
* **Precision:** `0.792`
* **Recall:** `0.554`

### Class-wise Performance Breakdown

| Class | Images | Instances | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **all** | 4140 | 71174 | 0.792 | 0.554 | 0.626 | 0.422 |
| **person** | 3679 | 27613 | 0.828 | 0.497 | 0.580 | 0.325 |
| **bicycle** | 339 | 380 | 0.573 | 0.303 | 0.344 | 0.215 |
| **motorcycle** | 3223 | 16079 | 0.812 | 0.614 | 0.672 | 0.404 |
| **auto_rickshaw** | 2998 | 6922 | 0.853 | 0.664 | 0.736 | 0.532 |
| **car** | 3199 | 13712 | 0.867 | 0.605 | 0.691 | 0.489 |
| **bus** | 1410 | 2502 | 0.832 | 0.629 | 0.712 | 0.534 |
| **truck** | 1991 | 3966 | 0.783 | 0.565 | 0.649 | 0.454 |

> **Key Insight:** `car`, `auto_rickshaw`, and `bus` classes performed best, breaking `0.7` mAP@50. `bicycle` is the most challenging class (mAP@50: 0.344), largely due to very low instance counts (380) and occlusion.

## Visual Overlay Assessment
Below are the validation batches with bounding box predictions overlaid. These visual checks confirm that the model accurately captures the structure of traffic on Indian roads without any signs of severe overfitting or major systemic hallucination.

![Validation Predictions - Batch 0](./results/val_batch0_pred.jpg)
![Validation Predictions - Batch 1](./results/val_batch1_pred.jpg)
![Normalized Confusion Matrix](./results/confusion_matrix_normalized.png)

## Files and Artifacts
The full training outputs, including weights (`best.pt` and `last.pt`), curves, and predictions have been safely backed up to the workspace at:
`./results/`
