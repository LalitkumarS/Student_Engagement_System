# Student Engagement Detection using Computer Vision

A computer vision and deep learning system for detecting student engagement from video-based facial and head-pose information.

The project extracts facial landmarks and head-pose features from video frames using **MediaPipe and OpenCV**, constructs fixed-length temporal feature sequences, and classifies engagement using a **1D Convolutional Neural Network with an attention mechanism** implemented in PyTorch.

---

## 🎯 Project Overview

Student engagement can be difficult to measure manually in video-based learning environments.

This project explores an automated approach by extracting visual and temporal facial information from student video clips and using deep learning to classify engagement levels.

### Core pipeline

```text
Student Video
      ↓
Frame Extraction
      ↓
MediaPipe Face Mesh
      ↓
Facial Landmark Extraction
      ↓
Head Pose Estimation
      ↓
Temporal Feature Construction
      ↓
1D CNN
      ↓
Attention Mechanism
      ↓
Engagement Classification
```

---

## ✨ Key Features

- Video frame extraction using OpenCV
- Facial landmark extraction using MediaPipe Face Mesh
- Head-pose estimation
- Pitch, yaw and roll features
- Translation vector features
- Frame-to-frame motion information
- Fixed-length temporal sequences
- 1D CNN-based feature learning
- Attention mechanism
- PyTorch model training
- GPU support when CUDA is available
- Stratified train/test split

---

## 👁️ Computer Vision Pipeline

### 1. Frame Extraction

Video clips are processed using OpenCV.

Frames are sampled using a configurable frame gap to reduce the number of frames processed.

```text
Video
 ↓
OpenCV VideoCapture
 ↓
Sampled Frames
```

---

## 2. Facial Landmark Extraction

MediaPipe Face Mesh is used to detect facial landmarks.

The implementation processes one face per frame and extracts the 3D normalized landmark coordinates.

Each landmark contributes:

```text
x
y
z
```

These landmark features are used as the primary visual representation of the student's face.

---

## 3. Head Pose Estimation

The system estimates head orientation using selected facial landmarks and OpenCV's `solvePnP`.

The extracted head-pose information includes:

```text
Pitch
Yaw
Roll
Translation X
Translation Y
Translation Z
```

This provides additional information about the student's head orientation.

---

## 4. Temporal Feature Construction

The system processes feature sequences rather than treating every frame independently.

Frame-to-frame feature differences are calculated to capture motion.

The implementation selects the frames associated with the largest feature differences and constructs a fixed-length sequence.

The current maximum sequence length is:

```text
30 frames
```

Sequences shorter than the target length are padded with zeros.

---

# 🧠 Deep Learning Model

The project uses a **1D CNN with an attention mechanism** implemented in PyTorch.

### Architecture

```text
Input Feature Sequence
        ↓
1D Convolution
64 Filters
        ↓
ReLU
        ↓
1D Convolution
128 Filters
        ↓
ReLU
        ↓
Attention Layer
        ↓
Fully Connected Layer
        ↓
Engagement Classification
```

### CNN configuration

The model uses:

- Conv1D: 64 filters
- Conv1D: 128 filters
- Kernel size: 3
- ReLU activation

The learned temporal representation is then passed through an attention layer before classification.

---

## 🔎 Attention Mechanism

The attention layer learns a weight for each temporal feature representation.

The weighted representations are aggregated before being passed to the final classification layer.

This allows the model to emphasize more informative parts of the feature sequence.

---

## 🏋️ Training

The training pipeline uses:

- PyTorch
- NumPy
- Scikit-learn
- TensorDataset
- DataLoader
- Adam optimizer
- CrossEntropyLoss

### Training configuration

```text
Optimizer: Adam
Learning Rate: 0.001
Batch Size: 64
Epochs: 15
```

The implementation automatically uses CUDA when available:

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
```

---

## 📊 Dataset

The project uses the **DAiSEE dataset** structure for video-based student engagement analysis.

The repository contains:

- Training split
- Validation split
- Test split
- Video metadata files
- Labels
- Preprocessed feature data

The current saved feature dataset contains:

```text
Samples: 619
Feature dimension: 1434
```

The saved labels currently contain three observed label values in the provided processed dataset:

```text
1
2
3
```

The neural network is configured with four output classes, following the four-class design of the model architecture.

---

## 🧩 Feature Representation

Each processed frame contains:

### Facial landmarks

MediaPipe Face Mesh provides normalized:

```text
x, y, z
```

coordinates for facial landmarks.

### Head pose

The system additionally extracts:

```text
Pitch
Yaw
Roll
Translation X
Translation Y
Translation Z
```

These features are combined into the temporal representation used by the neural network.

---

## 📁 Project Structure

```text
Student_Engagement_System/
│
├── data/
│   ├── dataset/
│   │   ├── X.npy
│   │   └── y.npy
│   │
│   └── raw_videos/
│       ├── DataSet/
│       │   ├── Train/
│       │   ├── Validation/
│       │   └── Test/
│       ├── GenderClips/
│       ├── Test.txt
│       ├── Train.txt
│       ├── Validation.txt
│       ├── extract_frames.py
│       └── hog.py
│
├── models/
│   ├── cnn_attention.py
│   ├── ensemble.py
│   └── tcn.py
│
├── preprocessing/
│   ├── build_dataset.py
│   ├── extract_frames.py
│   └── mediapipe_features.py
│
├── train.py
├── test.py
└── README.md
```

---

## ⚙️ Installation

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install the required libraries:

```bash
pip install torch torchvision torchaudio
pip install numpy pandas scikit-learn opencv-python mediapipe
```

---

## ▶️ Running the Pipeline

### Step 1 — Extract frames

The frame extraction script processes the videos and saves sampled frames.

```bash
python data/raw_videos/extract_frames.py
```

---

### Step 2 — Extract MediaPipe features

Run:

```bash
python preprocessing/mediapipe_features.py
```

This extracts:

- Facial landmarks
- Head pose
- Translation features

and stores the resulting feature sequences.

---

### Step 3 — Build the dataset

Run:

```bash
python preprocessing/build_dataset.py
```

This creates:

```text
data/dataset/X.npy
data/dataset/y.npy
```

---

### Step 4 — Train the model

Run:

```bash
python train.py
```

The trained model is saved as:

```text
engagement_model.pth
```

---

## ⚠️ Dataset and Repository Notes

The repository contains processed dataset arrays and dataset metadata/scripts.

The complete raw video dataset may need to be obtained separately depending on how the repository is distributed.

Before running the full preprocessing pipeline, ensure the expected dataset and label paths are available.

The preprocessing scripts expect paths such as:

```text
data/raw_videos/DataSet/
data/raw_videos/Labels/AllLabels.csv
data/frames/
data/features/
```

---

## 🧪 Current Model Status

The repository currently contains the implemented:

**CNN + Attention model**

The files:

```text
models/ensemble.py
models/tcn.py
```

are currently placeholders and are not used by the training pipeline.

Therefore, the main implemented model in this repository is:

> **1D CNN + Attention**

---

## 🔮 Future Improvements

- Add a dedicated evaluation script
- Report accuracy, precision, recall and F1-score
- Add confusion matrix visualization
- Add validation-based model selection
- Address class imbalance
- Add temporal models such as TCN/LSTM
- Compare CNN-only and CNN+Attention performance
- Add real-time webcam/video inference
- Add engagement visualization over time
- Improve dataset preprocessing and reproducibility
- Add automated testing

---

## 👨‍💻 Author

**Lalitkumar S**

B.Tech Information Technology  
Kongu Engineering College

Interested in:

- Machine Learning
- Deep Learning
- Computer Vision
- AI Engineering
- Software Engineering
