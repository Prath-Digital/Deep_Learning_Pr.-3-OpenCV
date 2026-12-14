# Deep Learning PR 3 — OpenCV & Real-Time Computer Vision

## Classical Image Processing to Deep-Learning Face & Object Detection Pipeline (`OpenCV 5.0` + `YuNet` + `YOLOv8n`)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![OpenCV 5.0.0](https://img.shields.io/badge/OpenCV-5.0.0-green.svg)](https://opencv.org/)
[![Ultralytics YOLOv8](https://img.shields.io/badge/Ultralytics-YOLOv8n-purple.svg)](https://github.com/ultralytics/ultralytics)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-2.6%20CUDA-orange.svg)](https://pytorch.org/)
[![YuNet ONNX](https://img.shields.io/badge/Face%20Detector-YuNet%20ONNX-teal.svg)](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
[![Status: Complete](https://img.shields.io/badge/Status-100%25%20Complete-brightgreen.svg)]()

---

## 📌 Executive Overview & Project Scope

Production computer vision systems rarely rely on raw neural networks in isolation—surveillance, retail analytics, and edge inspection pipelines pair fast, deterministic classical pre-processing (morphological noise removal, bitwise ROI masking, and histogram-based exposure diagnostics) with compact deep-learning detectors.

This repository delivers **five end-to-end computer vision modules** plus a unified real-time hybrid pipeline inside a single reproducible notebook ([`CV_PR3.ipynb`](CV_PR3.ipynb)) and exported HTML report ([`CV_PR3.html`](CV_PR3.html)), accompanied by pretrained ONNX/PyTorch weights in [`data/models/`](data/models/), sample video streams in [`data/videos/`](data/videos/), and `15` high-resolution diagnostic figures in [`plots/`](plots/).

### Core Modules Implemented:

1. **Task 1 — Environment Setup & Morphological Operations (`OpenCV 5.0.0`):** Grayscale/colour image I/O verification (`sudoku.png`, `baboon.jpg`), binary thresholding at `127` (`smarties.png`), `5×5` erosion/dilation/opening/closing analysis, and a `3×3` structuring-element (`RECT`, `ELLIPSE`, `CROSS` × `3`, `5`, `9`) salt-and-pepper denoising benchmark (`MORPH_ELLIPSE 3×3` best IoU: `0.9826`).
2. **Task 2 — Bitwise Operations & Image Histograms:** Pixel-level boolean mask algebra (`AND`, `OR`, `XOR`, `NOT`), circular ROI extraction (`lena.jpg`), OpenCV logo watermark compositing (`fruits.jpg`), grayscale + B/G/R channel intensity histograms, and linear gain/offset exposure analysis via `cv2.convertScaleAbs(alpha, beta)`.
3. **Task 3 — Face Detection with YuNet (`cv2.FaceDetectorYN`):** Anchor-free CNN face + 5-landmark detection across frontal, side-profile (`0.862`), sunglasses-occluded (`0.906`), and multi-person (`zidane.jpg`) scenes, live webcam stream testing (`60.11 FPS`), `score_threshold` sensitivity (`0.5 / 0.7 / 0.9`), and `51×51` Gaussian privacy blurring.
4. **Task 4 — Object Detection with YOLOv8n (`yolov8n.pt`):** Pretrained 80-class COCO inference on static scenes (`bus.jpg`, `zidane.jpg`, `messi5.jpg`) and webcam stream (`60.09 FPS`), `(conf × iou)` grid tuning + duplicate-box NMS comparison (`iou=0.95` vs `0.45`), and per-class tally across `7` test images (`31` detections across `8` classes).
5. **Task 5 — Integrated Pipeline & Final Benchmark:** Unified dual-layer stream combining `3×3` `MORPH_ELLIPSE` opening + YuNet (green) + YOLOv8n (red), noisy-frame recovery evaluation (`4%` S&P noise: restores faces `1 → 2` and suppresses spurious YOLO detections `5 → 2`), and 100-frame `640×480` FPS benchmarking (`79.6` vs `177.3` vs `52.8 FPS`).

---

## 📊 Datasets & Pretrained Models Reference

| Resource | Category | Source & License | Specifications / Size | Usage in Pipeline |
| :--- | :--- | :--- | :--- | :--- |
| **OpenCV Sample Images** | Static Test Pack | [OpenCV Samples](https://github.com/opencv/opencv/tree/master/samples/data) (BSD-3-Clause) | `baboon.jpg`, `lena.jpg`, `smarties.png`, `sudoku.png`, `fruits.jpg`, `messi5.jpg`, `opencv-logo.png` | Image I/O, binary morphology, bitwise masking/watermarking, histograms, YOLO eval |
| **Ultralytics Sample Images** | Multi-Object Scenes | [Ultralytics Assets](https://github.com/ultralytics/ultralytics/tree/main/ultralytics/assets) (AGPL-3.0) | `bus.jpg`, `zidane.jpg` | Multi-object COCO detection, `(conf, iou)` NMS tuning, noisy pre-cleaning |
| **OpenCV Zoo Crowd Sample** | Dense Faces | [OpenCV Zoo — YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) (MIT / Apache-2.0) | `largest_selfie.jpg` | High-density multi-scale face threshold benchmarking (`205 / 92 / 16` faces) |
| **Pose & Occlusion Portraits** | Face Edge Cases | Wikimedia Commons ([Side-profile](https://commons.wikimedia.org/wiki/File:Side_Profile_of_Sir_Eric_Errington,_Bt.png), [Sunglasses](https://commons.wikimedia.org/wiki/File:Woman_with_sunglasses.jpg)) | `profile_face.jpg`, `sunglasses_face.jpg` | Side-profile and partial sunglasses occlusion testing for YuNet |
| **Sample Video & Demo Clip** | Video Streams | [OpenCV `vtest.avi`](https://github.com/opencv/opencv/tree/master/samples/data) + generated `yolo_annotated_demo.mp4` | `640×480` / `768×576` surveillance stream | Deterministic fallback for `VideoCapture(0)`, 100-frame FPS benchmark, demo clip |
| **YuNet Face Detector** | Pretrained ONNX | [`face_detection_yunet_2023mar.onnx`](data/models/face_detection_yunet_2023mar.onnx) ([OpenCV Zoo](https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx)) | `227 KB` ONNX (`cv2.FaceDetectorYN_create`) | Real-time bounding boxes, 5 facial landmarks, confidence scores, privacy blur |
| **YOLOv8n Object Detector** | Pretrained PyTorch | [`yolov8n.pt`](data/models/yolov8n.pt) ([Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), AGPL-3.0) | `~3.2M` params (`6.2 MB`, COCO 80 classes) | Real-time multi-class bounding boxes on CUDA (`torch 2.6.0+cu124`) |

---

## 🔬 Core Pipelines & Design Rationale

### 1. Morphological Operations & Kernel Benchmark (`plots/morphology_grid.png`, `plots/morphology_kernel_grid.png`)

- **Pipeline:** `cv2.cvtColor(BGR2GRAY) -> cv2.threshold(127, 255, THRESH_BINARY_INV) -> cv2.erode / dilate / morphologyEx(OPEN, CLOSE)` with `5×5` rectangular and `3×3`–`9×9` `RECT` / `ELLIPSE` / `CROSS` kernels.
- **Design Rationale:** Erosion acts as a local minimum filter (stripping isolated white salt speckles and shrinking boundaries), while dilation acts as a local maximum filter (expanding foreground regions and closing dark pinholes). Applying `Open → Close` on a `3%` salt + `3%` pepper corrupted `smarties.png` mask shows that **`MORPH_ELLIPSE (3×3)` achieves the highest structural fidelity (`IoU = 0.9826`)**, removing impulse noise without squaring off circular object contours (`9×9` `MORPH_RECT` degrades to `IoU = 0.417`).

### 2. Bitwise Masking & Intensity Histograms (`plots/bitwise_operations.png`, `plots/histogram_comparison.png`)

- **Pipeline:** `cv2.bitwise_{and, or, xor, not}()` on `300×300` binary masks, circular ROI extraction on `lena.jpg`, foreground/background mask compositing on `fruits.jpg`, `cv2.calcHist([img], [ch], None, [256], [0, 256])`, and `cv2.convertScaleAbs(alpha, beta)`.
- **Design Rationale:** Bitwise logic isolates arbitrary spatial regions and blends transparent overlays in sub-millisecond time (`~3,354+ FPS`). Linear gain/offset transforms shift pixel distributions predictably: on `lena.jpg` (`Mean=124.2, Std=47.9`), `alpha=1.5, beta=30` widens spread (`Mean=192.7, Std=51.3`) but introduces highlight clipping at `255`, whereas `alpha=0.7, beta=-30` compresses contrast (`Mean=59.6, Std=29.7`) and risks crushed shadows—making histogram checks essential before running downstream detectors.

### 3. YuNet Face Detector (`data/models/face_detection_yunet_2023mar.onnx`)

- **Architecture:** Lightweight anchor-free CNN shipped natively in OpenCV 5.0 via `cv2.FaceDetectorYN_create()` (`nms_threshold=0.3`, `top_k=5000`), outputting `[x, y, w, h]`, 5 facial landmarks (eyes, nose tip, mouth corners), and confidence in a single pass.
- **Design Rationale:** Unlike brittle Haar cascades, YuNet generalises across pose and occlusion—scoring **`0.909`** on `lena.jpg`, **`0.862`** on side-profile `profile_face.jpg`, **`0.906`** on sunglasses-occluded `sunglasses_face.jpg`, and **`[0.939, 0.901]`** on `zidane.jpg`. Tuning `score_threshold` (`0.5 / 0.7 / 0.9`) reveals a clear precision-recall curve: `0.5` captures `205` crowd faces on `largest_selfie.jpg` but triggers `1` false positive on `sudoku.png`; `0.7` eliminates texture false positives (`0` on `sudoku.png`, `92` on `largest_selfie.jpg`); `0.9` drops distant crowd recall to `16`.

### 4. YOLOv8n Object Detector (`data/models/yolov8n.pt`)

- **Architecture:** Single-stage CSPDarknet-style backbone with FPN/PAN neck and decoupled detection head (`~3.2M` parameters, `80` COCO classes), running on PyTorch `2.6.0+cu124` CUDA GPU.
- **Design Rationale:** Grid-based single-pass inference predicts boxes and class probabilities simultaneously, reaching **`177.29 FPS` (`5.64 ms/frame`)** on `640×480` frames. Adjusting `(conf, iou)` controls candidate filtering and Non-Max Suppression: on `bus.jpg` (`conf=0.25`), relaxing NMS to `iou=0.95` leaves **`8` overlapping boxes**, whereas standard NMS (`iou=0.45`) cleans duplicates to **`6` boxes**. Across `7` diverse images (`31` detections), `person` (`15`), `sports ball` (`6`), and `orange` (`5`) dominate, while out-of-distribution textures expose COCO label priors (`baboon.jpg → person`, `smarties.png → sports ball/orange/apple`, `lena.jpg` feathered hat `→ umbrella`).

### 5. Integrated Hybrid Pipeline (`annotate_integrated`)

- **Pipeline:** Conditional `3×3` `MORPH_ELLIPSE` `MORPH_OPEN` → `YuNet` (`score_threshold=0.7`, green boxes) → `YOLOv8n` (`conf=0.25`, red boxes) overlaid on one BGR stream.
- **Design Rationale:** On `zidane.jpg` corrupted with `4%` salt-and-pepper noise, raw inference loses a face (`2 → 1`) and hallucinates extra YOLO boxes (`3 → 5`). Applying a lightweight `3×3` `MORPH_OPEN` pre-cleaner restores both YuNet faces (`1 → 2`) and removes spurious YOLO detections (`5 → 2`) while running the combined dual-detector pipeline at **`52.78 FPS` (`18.95 ms/frame`)**.

---

## 📈 Key Visualizations & Diagnostic Findings

### Task 1: Morphological Operations & Structuring-Element Benchmark

|                 1×5 Morphological Operations (`smarties.png`, `5×5` Kernel)                 |                    3×3 Kernel Shape × Size IoU Comparison (`3%` S&P Noise)                    |
| :-----------------------------------------------------------------------------------------: | :-------------------------------------------------------------------------------------------: |
|                     ![Morphological Operations Grid](plots/morphology_grid.png)                     |                      ![Morphology Kernel Grid](plots/morphology_kernel_grid.png)                      |
| _Figure 1: Erosion shrinks masks & removes speckles; Opening preserves candy size without noise._ | _Figure 2: `MORPH_ELLIPSE (3×3)` achieves the top `0.9826` IoU; `9×9` kernels over-erode shapes._ |

---

### Task 2: Bitwise Masking, ROI Compositing & Exposure Histograms

|                     Boolean Logic on `300×300` Binary Masks                      |                  Circular ROI Extraction & Watermark Compositing                   |
| :------------------------------------------------------------------------------: | :--------------------------------------------------------------------------------: |
|                  ![Bitwise Operations](plots/bitwise_operations.png)                  |                    ![Masked Overlay](plots/masked_overlay.png)                     |
| _Figure 3: `bitwise_and`, `bitwise_or`, `bitwise_xor`, and `bitwise_not` mask algebra._ | _Figure 4: Circular `lena.jpg` ROI and non-white OpenCV logo composited onto `fruits.jpg`._ |

|                   Grayscale & Per-Channel B/G/R Histograms (`fruits.jpg`)                   |                     `convertScaleAbs(alpha, beta)` Exposure & Histogram Shift                     |
| :-------------------------------------------------------------------------------------------: | :-----------------------------------------------------------------------------------------------: |
|                      ![Colour Histograms](plots/color_histograms.png)                       |                       ![Histogram Comparison](plots/histogram_comparison.png)                       |
| _Figure 5: Channel-wise intensity spread showing dominant mid-tone and red-orange peaks._ | _Figure 6: `alpha=1.5, beta=30` clips at `255` (`Mean=192.7`); `alpha=0.7, beta=-30` compresses (`Mean=59.6`)._ |

---

### Task 3: YuNet Face Detection, Threshold Sensitivity & Privacy Blur

|        Multi-Pose, Occluded & Multi-Person YuNet Detections (`thresh=0.7`)         |
| :--------------------------------------------------------------------------------: |
|          ![YuNet Face Detection Comparison](plots/face_detection_comparison.png)           |
| _Figure 7: YuNet detects frontal (`0.909`), side-profile (`0.862`), sunglasses (`0.906`), and multi-person (`0.939, 0.901`) faces with 5 landmarks._ |

|            Score-Threshold Sensitivity (`0.5 / 0.7 / 0.9`) & `51×51` Gaussian Privacy Blur            |
| :----------------------------------------------------------------------------------------------------: |
|                    ![YuNet Threshold and Blur](plots/yunet_threshold_and_blur.png)                     |
| _Figure 8: `thresh=0.7` eliminates `sudoku.png` false positives (`1 → 0`) while cleanly anonymising detected faces._ |

---

### Task 4: YOLOv8n Object Detection, NMS Tuning & Per-Class Summary

|                 Pretrained YOLOv8n (`conf=0.25`) Across `bus.jpg`, `zidane.jpg`, `messi5.jpg`                 |
| :-------------------------------------------------------------------------------------------------------------: |
|                                ![YOLOv8n Detections](plots/yolo_detections.png)                                 |
| _Figure 9: Simultaneous multi-class COCO detections (`bus:1, person:4, stop sign:1`; `person:2, tie:1`; `person:7, sports ball:1`)._ |

|               Confidence × NMS IoU Curve & Duplicate Suppression (`bus.jpg`)               |               Per-Class Detection Tally Across `7` Test Images (`31` Total)                |
| :----------------------------------------------------------------------------------------: | :----------------------------------------------------------------------------------------: |
|                    ![YOLO Threshold & NMS](plots/yolo_threshold_nms.png)                    |                     ![YOLO Class Summary](plots/yolo_class_summary.png)                     |
| _Figure 10: Standard NMS (`iou=0.45`) suppresses relaxed `iou=0.95` duplicates (`8 → 6` boxes)._ | _Figure 11: `person` (`15`), `sports ball` (`6`), and `orange` (`5`) across `8` COCO classes._ |

---

### Task 5: Integrated Dual-Layer Pipeline, Pre-Cleaning & FPS Benchmark

|                 Unified Pipeline (`Green = YuNet`, `Red = YOLOv8n`) on `zidane.jpg` & `vtest.avi`                  |
| :-----------------------------------------------------------------------------------------------------------------: |
|                              ![Integrated Pipeline](plots/integrated_pipeline.png)                              |
| _Figure 12: Dual-layer overlay (`2` faces + `3` objects on `zidane.jpg`; `1` face + `6` objects on `vtest.avi` frame 0)._ |

|         Morphological Pre-Cleaning on `4%` Salt-and-Pepper Noisy Frame (`zidane.jpg`)         |
| :-------------------------------------------------------------------------------------------: |
|               ![Morphological Pre-Cleaning](plots/morph_precleaning_comparison.png)               |
| _Figure 13: `3×3` `MORPH_OPEN` restores missed YuNet face (`1 → 2`) and cuts noisy YOLO false boxes (`5 → 2`)._ |

|                  100-Frame `640×480` Throughput (`FPS`)                  |               End-to-End Classical vs Deep-Learning Comparison Matrix                |
| :----------------------------------------------------------------------: | :----------------------------------------------------------------------------------: |
|                 ![FPS Comparison](plots/fps_comparison.png)                  |                       ![Results Table](plots/results_table.png)                        |
| _Figure 14: `YuNet` (`79.6 FPS`), `YOLOv8n` (`177.3 FPS`), Combined (`52.8 FPS`)._ | _Figure 15: Visual synthesis of detection scope, lighting robustness, FPS, and deployment fit._ |

---

## 🏆 Full Quantitative Results Matrix

| Technique / Stage | Type | What It Detects / Outputs | Lighting Robustness | Measured Throughput (`640×480`) | Ideal Deployment Use Case |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Morphological Ops** (`erode`, `dilate`, `OPEN`, `CLOSE`) | Classical | Binary noise, holes, foreground boundaries | Low (depends on thresholding) | **~8,603 FPS** | Denoising masks before contour / ROI extraction |
| **Bitwise Operations** (`AND`, `OR`, `XOR`, `NOT`) | Classical | Spatial ROIs, mask intersections, overlays | N/A (binary mask algebra) | **~3,354+ FPS** | ROI masking, privacy cutouts, watermarking |
| **Histograms & `convertScaleAbs`** | Classical | Intensity spread, exposure clipping | Diagnostic + corrective (`alpha`/`beta`) | **~3,354+ FPS** | Detecting & fixing low-light or washed-out feeds |
| **YuNet Face Detector** (`cv2.FaceDetectorYN`) | Deep Learning (CNN) | Human faces + 5 facial landmarks + score | High (varied lighting & pose) | **79.6 FPS** (`12.56 ms`) | Real-time face tracking, attendance, privacy blur |
| **YOLOv8n Detector** (`ultralytics.YOLO`) | Deep Learning (Single-stage) | 80 COCO object classes + bounding boxes | High (multi-scale CNN features) | **177.3 FPS** (`5.64 ms`) | Multi-class retail, traffic, smart surveillance |
| **Integrated Pipeline** (`MORPH_OPEN` + YuNet + YOLOv8n) | Hybrid (Classical + DL) | Denoised faces + 80 COCO classes together | Very High (pre-cleaned + deep features) | **52.8 FPS** (`18.95 ms`) | End-to-end edge monitoring & anonymised analytics |

---

## 💡 Key Technical Insights & Takeaways

- **Classical + Deep Learning Synergy:** Classical `3×3` `MORPH_ELLIPSE` opening executes at **`~8,603 FPS`** (`< 0.12 ms/frame`) yet prevents `4%` impulse sensor noise from dropping YuNet faces (`2 → 1 → 2`) or inflating spurious YOLO boxes (`5 → 2`).
- **Hardware-Independent FPS Benchmarking:** Live webcam loops (`Cells 28 & 36`) capped at **`60.11 FPS`** (`YuNet`) and **`60.09 FPS`** (`YOLOv8n`) due to camera frame delivery; buffering `100` identical `640×480` frames isolates true algorithmic throughput (**`79.6 FPS`** vs **`177.3 FPS`** vs **`52.8 FPS`**).
- **Threshold Calibration Drives Deployment Quality:** Setting YuNet `score_threshold=0.7` removes background false positives (`sudoku.png: 1 → 0`), while standard YOLO NMS (`iou=0.45`) eliminates overlapping duplicate boxes (`8 → 6` on `bus.jpg`).
- **Edge vs. Cloud Scaling:** For edge hardware (Raspberry Pi 5 / Jetson Nano), export `yolov8n` to **ONNX/NCNN/TensorRT FP16/INT8** and trigger `MORPH_OPEN` conditionally only when frame noise spikes; for cloud GPUs, upgrade to `yolov8m`/`yolov8l` at higher input resolutions to recover distant small objects (`largest_selfie.jpg`, `messi5.jpg`).

---

## 🎥 Video

- **Walkthrough Video (Face + Screen):**
  <video src="CV_PR3_Prath_Udhnawala_11120.mp4" controls width="640" height="360">Your environment doesn't support this video</video>
- **Annotated Demo Stream:** [`data/videos/yolo_annotated_demo.mp4`](data/videos/yolo_annotated_demo.mp4) (YOLOv8n inference exported from `vtest.avi`).

---

## 📁 Repository Structure

```text
Deep_Learning_Pr.-3-OpenCV/
├── CV_PR3.ipynb                               # Complete executed notebook (Tasks 1–5, 53 cells)
├── CV_PR3.html                                # Exported HTML report of the executed notebook
├── requirements.txt                           # Python dependencies (OpenCV 5.0.0, Ultralytics, NumPy, Matplotlib)
├── .gitignore                                 # Ignores caches, checkpoints, .venv, and YOLO runs/
├── README.md                                  # Project documentation & visual benchmark report
├── data/
│   ├── images/                                # 12 static test images (OpenCV, Ultralytics, OpenCV Zoo, Wikimedia)
│   ├── models/
│   │   ├── face_detection_yunet_2023mar.onnx  # Pretrained YuNet ONNX face detector weights
│   │   └── yolov8n.pt                         # Pretrained Ultralytics YOLOv8-Nano COCO weights
│   └── videos/
│       ├── vtest.avi                          # Public OpenCV sample surveillance stream
│       └── yolo_annotated_demo.mp4            # Annotated YOLOv8n demo clip generated in Task 4.2
└── plots/
    ├── bitwise_operations.png                 # Task 2.1: 2×3 binary mask bitwise logic grid
    ├── color_histograms.png                   # Task 2.3: Grayscale & B/G/R intensity histograms
    ├── face_detection_comparison.png          # Task 3.2: Multi-pose & occluded YuNet detections
    ├── fps_comparison.png                     # Task 5.3: 100-frame throughput bar chart
    ├── histogram_comparison.png               # Task 2.4: Brightness/contrast alpha-beta shift
    ├── integrated_pipeline.png                # Task 5.1: Unified YuNet (green) + YOLO (red) frames
    ├── masked_overlay.png                     # Task 2.2: Circular ROI & logo watermark compositing
    ├── morph_precleaning_comparison.png       # Task 5.2: Clean vs noisy vs 3×3 MORPH_OPEN detection
    ├── morphology_grid.png                    # Task 1.3: 1×5 erosion/dilation/opening/closing grid
    ├── morphology_kernel_grid.png             # Task 1.4: 3×3 kernel shape × size IoU comparison
    ├── results_table.png                      # Task 5.4: End-to-end visual comparison table
    ├── yolo_class_summary.png                 # Task 4.4: Per-class COCO detection bar chart
    ├── yolo_detections.png                    # Task 4.1: Static YOLOv8n detections
    ├── yolo_threshold_nms.png                 # Task 4.3: Conf × IoU curve & NMS deduplication
    └── yunet_threshold_and_blur.png           # Task 3.4: Score-threshold chart & 51×51 privacy blur
```

---

## 💻 Installation & Reproduction Guide

### Prerequisites

- Python `3.10+`
- `OpenCV 5.0.0` (`opencv-python`, `opencv-contrib-python`) and CUDA-enabled PyTorch (optional for GPU acceleration; falls back to CPU)

### Step 1: Clone the Repository

```bash
git clone https://github.com/Prath-Digital/Deep_Learning_Pr.-3-OpenCV.git
cd Deep_Learning_Pr.-3-OpenCV
```

### Step 2: Create Virtual Environment & Install Dependencies

```bash
# Windows (PowerShell)
python -m venv cv_env
.\cv_env\Scripts\Activate.ps1

pip install -r requirements.txt
```

### Step 3: Execute the Complete Notebook

```bash
jupyter nbconvert --to notebook --execute --inplace CV_PR3.ipynb
```

> **Interactive Webcam Note:** `SHOW_LIVE_WINDOW = False` is set by default for non-blocking execution (falling back to `data/videos/vtest.avi` if no camera is detected). Set `SHOW_LIVE_WINDOW = True` in Task 1.1 to open live OpenCV windows (press `q` to quit).

---

## ✅ Submission Checklist

- [x] **Top-to-Bottom Execution:** `CV_PR3.ipynb` runs end-to-end with all outputs visible and exported to `CV_PR3.html`.
- [x] **Task 1 (Morphology):** Verified `OpenCV 5.0.0`, `1×5` operations grid, `3×3` kernel shape × size IoU grid (`MORPH_ELLIPSE 3×3`, `0.9826`), and min/max filtering analysis.
- [x] **Task 2 (Bitwise & Histograms):** `2×3` bitwise logic grid, circular ROI + logo watermark, grayscale/B/G/R histograms, and `convertScaleAbs` exposure diagnostics.
- [x] **Task 3 (YuNet Face Detection):** Multi-pose/occlusion detections (`face_detection_comparison.png`), webcam FPS (`60.11 FPS`), `0.5 / 0.7 / 0.9` threshold benchmark, and `51×51` privacy blur.
- [x] **Task 4 (YOLOv8n Object Detection):** Static & webcam (`60.09 FPS`) detections, `(conf × iou)` NMS deduplication, per-class summary (`31` detections across `8` classes), and `yolo_annotated_demo.mp4`.
- [x] **Task 5 (Integrated Pipeline):** Unified `YuNet + YOLOv8n` overlay, `3×3` `MORPH_OPEN` noisy-frame recovery, 100-frame `640×480` FPS benchmark (`79.6 / 177.3 / 52.8 FPS`), and final comparison table.
- [ ] **Video & Push:** Record `CV_PR3_Prath_Udhnawala_11120.mp4`, verify playback under `## 🎥 Video`, commit, and push to GitHub.
