# Deep Learning PR 3 — Classical Image Processing to Real-Time Object & Face Detection (OpenCV 5.0 + YOLOv8)

An end-to-end Computer Vision pipeline progressing from classical pixel-level image processing (morphological operations, bitwise masking, and histogram analysis) to modern deep-learning-based face detection (**YuNet** via OpenCV 5.0 `cv2.FaceDetectorYN`) and 80-class object detection (**Ultralytics YOLOv8n**), unified in a single real-time stream with FPS benchmarking.

---

## Project Structure

```text
├── CV_PR3.ipynb                  # Complete executed Jupyter Notebook (Tasks 1–5)
├── CV_PR3.html                   # Exported HTML report of the executed notebook
├── requirements.txt              # Project dependencies (OpenCV 5.0.0, Ultralytics, NumPy, Matplotlib)
├── README.md                     # Documentation, visual results, comparison table, and video link
├── data/
│   ├── images/                   # Static test image pack (OpenCV samples, Ultralytics, Wikimedia)
│   ├── models/                   # Pretrained weights: face_detection_yunet_2023mar.onnx, yolov8n.pt
│   └── videos/                   # Sample stream (vtest.avi) & annotated demo clip
└── plots/                        # Exported figures and comparison tables
```

---

## Data & Model Sources

| Resource | Source & License | Usage |
| :--- | :--- | :--- |
| **OpenCV Sample Images & Video** (`baboon.jpg`, `lena.jpg`, `smarties.png`, `sudoku.png`, `fruits.jpg`, `messi5.jpg`, `opencv-logo.png`, `vtest.avi`) | [OpenCV Samples Repository](https://github.com/opencv/opencv/tree/master/samples/data) (BSD-3-Clause) | Thresholding, morphology, bitwise masking, histograms, detection fallback |
| **Ultralytics Sample Images** (`bus.jpg`, `zidane.jpg`) | [Ultralytics Assets](https://github.com/ultralytics/ultralytics/tree/main/ultralytics/assets) (AGPL-3.0) | Multi-object COCO detection, threshold/NMS tuning, noisy pre-cleaning |
| **OpenCV Zoo Crowd & Face Samples** (`largest_selfie.jpg`) | [OpenCV Zoo — YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) (MIT / Apache-2.0) | Dense multi-scale face threshold benchmarking |
| **Portraits for Pose & Occlusion** (`profile_face.jpg`, `sunglasses_face.jpg`) | Wikimedia Commons ([Side-profile portrait](https://commons.wikimedia.org/wiki/File:Side_Profile_of_Sir_Eric_Errington,_Bt.png), [Sunglasses portrait](https://commons.wikimedia.org/wiki/File:Woman_with_sunglasses.jpg)) | Side-profile and partial-occlusion evaluation for YuNet |
| **YuNet Face Detector** (`face_detection_yunet_2023mar.onnx`) | [OpenCV Zoo YuNet Model](https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx) | Real-time face bounding boxes + 5-point landmarks via `cv2.FaceDetectorYN_create()` |
| **YOLOv8n Object Detector** (`yolov8n.pt`) | [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0) | Real-time 80-class COCO object detection |

---

## Setup & Execution Steps

1. **Install dependencies** (Python 3.10+ recommended):
   ```bash
   pip install -r requirements.txt
   ```
2. **Verify data & model paths:** Static images reside in `data/images/`, model weights (`face_detection_yunet_2023mar.onnx` and `yolov8n.pt`) reside in `data/models/`, and sample video streams reside in `data/videos/`.
3. **Run the notebook:**
   Open `CV_PR3.ipynb` in Jupyter / VS Code and run **Kernel → Restart & Run All**.
   - By default, `SHOW_LIVE_WINDOW = False` enables non-blocking end-to-end execution while benchmarking real-time FPS via `cv2.VideoCapture(0)` (falling back to `data/videos/vtest.avi` if no webcam is available).
   - Set `SHOW_LIVE_WINDOW = True` in Task 1.1 when recording interactive live webcam demos (press `q` to close OpenCV windows).

---

## Core Topics Covered

1. **Morphological Operations (`erode`, `dilate`, `MORPH_OPEN`, `MORPH_CLOSE`)**  
   Explores erosion and dilation as local minimum/maximum filters on binary masks (`smarties.png`) and evaluates 9 structuring-element combinations (`RECT`, `ELLIPSE`, `CROSS` × `3×3`, `5×5`, `9×9`) for salt-and-pepper denoising, where `MORPH_ELLIPSE` `3×3` achieves the best IoU (`0.9826`).
2. **Bitwise Operations (`AND`, `OR`, `XOR`, `NOT`)**  
   Demonstrates boolean mask algebra on geometric canvases and applies it to extract circular regions of interest (`bitwise_and`) and composite a logo watermark (`bitwise_and` + `bitwise_or`).
3. **Image Histograms & Contrast Adjustment (`calcHist`, `convertScaleAbs`)**  
   Computes grayscale and per-channel B/G/R intensity histograms and diagnoses exposure clipping caused by linear contrast gain (`alpha`) and brightness offset (`beta`) before feeding frames to deep detectors.
4. **Face Detection with YuNet (`cv2.FaceDetectorYN`, OpenCV 5.0)**  
   Runs YuNet on frontal, side-profile (`0.862`), sunglasses-occluded (`0.906`), and multi-person/crowd scenes (`largest_selfie.jpg`), benchmarks `score_threshold` (`0.5 / 0.7 / 0.9`), and implements Gaussian privacy blurring over detected faces.
5. **Object Detection with YOLOv8n & Integrated Real-Time Pipeline**  
   Evaluates pretrained `yolov8n.pt` across COCO scenes, demonstrates duplicate-box suppression via NMS `iou` tuning, integrates morphological pre-cleaning + YuNet (green) + YOLOv8n (red) on one stream, and benchmarks 100-frame FPS across all configurations.

---

## Key Visual Results (`/plots`)

### 1. Morphological Operations (Task 1.3)
![Morphological Operations Grid](plots/morphology_grid.png)  
*1×5 comparison of Original Binary, Erosion, Dilation, Opening, and Closing using a `5×5` kernel on `smarties.png`.*

### 2. Brightness/Contrast & Histogram Comparison (Task 2.4)
![Brightness Contrast and Histograms](plots/histogram_comparison.png)  
*Original vs brightened (`alpha=1.5, beta=30`) and darkened (`alpha=0.7, beta=-30`) images with their corresponding grayscale intensity histograms.*

### 3. YuNet Multi-Pose & Occlusion Face Detection (Task 3.2)
![YuNet Face Detection Comparison](plots/face_detection_comparison.png)  
*YuNet (`cv2.FaceDetectorYN`) detections with 5 facial landmarks and confidence scores across frontal, side-profile, sunglasses-occluded, and multi-person images.*

### 4. YOLOv8n Object Detections (Task 4.1)
![YOLOv8n Static Detections](plots/yolo_detections.png)  
*Pretrained YOLOv8n COCO detections across `bus.jpg`, `zidane.jpg`, and `messi5.jpg`.*

### 5. 100-Frame FPS Benchmark (Task 5.3)
![FPS Comparison Bar Chart](plots/fps_comparison.png)  
*Throughput benchmark over an identical 100-frame `640×480` sample comparing YuNet alone (`79.6 FPS`), YOLOv8n alone (`177.3 FPS` on CUDA), and the combined dual-layer pipeline (`52.8 FPS`).*

### 6. End-to-End Comparison Table (Task 5.4)
![Final Results Comparison Table](plots/results_table.png)  
*Summary of classical and deep-learning techniques across detection target, lighting robustness, measured FPS, and ideal deployment use-case.*

---

## Final Comparison Table

| Technique | Type | What It Detects | Lighting Robustness | Approx. FPS (`640×480`) | Best Use Case |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Morphological Ops** (`erode`, `dilate`, `OPEN`, `CLOSE`) | Classical | Binary noise, holes, foreground boundaries | Low (depends on thresholding) | ~8600 FPS | Denoising masks before contour/ROI extraction |
| **Bitwise Operations** (`AND`, `OR`, `XOR`, `NOT`) | Classical | Spatial ROIs, mask overlaps, overlays | N/A (binary mask algebra) | ~3350+ FPS | ROI cropping, restricted-zone masking, watermarking |
| **Histograms & `convertScaleAbs`** | Classical | Intensity spread, exposure clipping | Diagnostic + corrective (`alpha`/`beta`) | ~3350+ FPS | Low-light contrast enhancement & exposure checks |
| **YuNet Face Detector** (`cv2.FaceDetectorYN`) | Deep Learning (CNN) | Faces + 5 facial landmarks + score | High (handles varied lighting & pose) | ~79.6 FPS (CPU DNN) | Real-time face tracking, attendance, privacy blur |
| **YOLOv8n Detector** (`ultralytics.YOLO`) | Deep Learning (Single-stage) | 80 COCO object classes + boxes | High (multi-scale CNN features) | ~177.3 FPS (CUDA GPU) | General surveillance, retail footfall, traffic analytics |
| **Integrated Pipeline** (`MORPH_OPEN` + YuNet + YOLOv8n) | Hybrid (Classical + DL) | Denoised faces + 80 COCO classes | Very High (denoised + CNN generalization) | ~52.8 FPS (combined) | Smart surveillance & privacy-aware edge monitoring |

---

## Video

* **Recorded Explanation (`CV_PR3_YourName_GRID.mp4`):** `[Paste Google Drive (Anyone with link can view) or Unlisted YouTube URL here after recording]`
* Covers live notebook walkthrough (Tasks 1–5), verbal explanations of erosion/dilation, `alpha`/`beta` histograms, YuNet landmarks & score thresholds, YOLO grid + NMS trade-offs, live webcam demos (`SHOW_LIVE_WINDOW = True`), and the final FPS chart & comparison table.

---

## Tools & Technologies

* **Python 3.12** · **OpenCV (`cv2`) 5.0.0** (`opencv-python`, `opencv-contrib-python`)
* **Ultralytics YOLOv8 (`ultralytics`)** · **PyTorch (CUDA)**
* **NumPy** · **Matplotlib** · **Jupyter Notebook & `nbconvert`**
