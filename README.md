# 🤟 Sign Language Detection

> **A real-time sign language action recognition system using MediaPipe Holistic and an LSTM neural network.**

[![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow)](https://www.tensorflow.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green?logo=opencv)]
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Holistic-red)]
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter)]
[![Deep Learning](https://img.shields.io/badge/Deep%20Learning-LSTM-purple)]

---

## 📌 Overview

**Sign Language Detection** is a computer-vision and deep-learning project that recognizes sign language actions from a live webcam feed.

The system combines:

* **OpenCV** for real-time video capture and visualization
* **MediaPipe Holistic** for extracting body, face, and hand landmarks
* **TensorFlow / Keras** for deep-learning model development
* **LSTM (Long Short-Term Memory)** networks for temporal action recognition

Instead of classifying a single image, the system analyzes a **sequence of video frames**, allowing it to learn movement patterns over time.

### 🎯 Supported Actions

The current model recognizes three actions:

| Class | Action        |
| ----- | ------------- |
| 0     | 👋 `hello`    |
| 1     | 🙏 `thanks`   |
| 2     | ❤️ `iloveyou` |

---

# 🧠 How It Works

The system follows a sequential computer-vision pipeline:

```text
             Live Webcam Feed
                    │
                    ▼
          ┌───────────────────┐
          │      OpenCV       │
          │  Frame Capture    │
          └─────────┬─────────┘
                    │
                    ▼
          ┌───────────────────┐
          │ MediaPipe         │
          │ Holistic          │
          └─────────┬─────────┘
                    │
                    ▼
       ┌──────────────────────────┐
       │ Landmark Extraction      │
       │                          │
       │ • Pose                   │
       │ • Face                   │
       │ • Left Hand              │
       │ • Right Hand             │
       └────────────┬─────────────┘
                    │
                    ▼
          1,662 Features / Frame
                    │
                    ▼
          30-Frame Sequence
                    │
                    ▼
       ┌──────────────────────────┐
       │      LSTM Network        │
       │                          │
       │ LSTM → LSTM → LSTM       │
       │          ↓               │
       │     Dense Layers         │
       └────────────┬─────────────┘
                    │
                    ▼
          Softmax Classification
                    │
          ┌─────────┼─────────┐
          ▼         ▼         ▼
       Hello     Thanks    I Love You
```

---

# ✨ Features

### 🎥 Real-Time Video Processing

* Captures live video through a webcam
* Processes frames continuously
* Displays detected landmarks in real time
* Performs predictions while the user is signing

### 🖐️ Holistic Landmark Detection

MediaPipe Holistic is used to extract:

* Face landmarks
* Pose landmarks
* Left-hand landmarks
* Right-hand landmarks

The extracted landmarks are converted into a **1,662-dimensional feature vector for every frame**.

### 🧠 Temporal Action Recognition

The project uses a sequence-based approach rather than classifying individual images.

Each prediction uses:

```text
30 frames × 1,662 features
```

This allows the LSTM network to learn temporal patterns associated with different sign actions.

### 📊 Prediction Confidence

The real-time system uses a confidence threshold of:

```text
0.80
```

Only predictions exceeding this threshold are added to the recognized sentence.

### 📝 Sequential Recognition

The system maintains a short sequence of recognized actions and displays the detected signs directly on the webcam output.

---

# 🏗️ Model Architecture

The recognition model is a stacked LSTM network followed by fully connected layers.

```text
Input
(30, 1662)
     │
     ▼
LSTM — 64 units
     │
     ▼
LSTM — 128 units
     │
     ▼
LSTM — 64 units
     │
     ▼
Dense — 64
     │
     ▼
Dense — 32
     │
     ▼
Dense — 3
     │
     ▼
Softmax
     │
     ├── hello
     ├── thanks
     └── iloveyou
```

### Model Parameters

The trained architecture contains approximately:

```text
596,675 trainable parameters
```

The final layer contains three outputs corresponding to the three supported actions.

---

# 📊 Dataset & Feature Preparation

The project collects training sequences directly from webcam input.

For each action:

```text
30 video sequences
×
30 frames per sequence
```

The three classes therefore produce:

```text
3 actions × 30 sequences = 90 sequences
```

The resulting feature tensor has the shape:

```text
(90, 30, 1662)
```

### Landmark Feature Composition

Each frame contains:

| Landmark   |        Features |
| ---------- | --------------: |
| Pose       |    33 × 4 = 132 |
| Face       | 468 × 3 = 1,404 |
| Left Hand  |     21 × 3 = 63 |
| Right Hand |     21 × 3 = 63 |
| **Total**  |       **1,662** |

---

# 🔄 Processing Pipeline

The complete workflow is:

```text
Webcam
  ↓
Frame Capture
  ↓
MediaPipe Holistic
  ↓
Landmark Extraction
  ↓
Feature Vector
  ↓
30-Frame Sliding Window
  ↓
LSTM Model
  ↓
Softmax Probabilities
  ↓
Confidence Filtering
  ↓
Recognized Action
```

---

# 🧪 Model Training

The data is split into training and testing subsets using `train_test_split`.

The current notebook uses a **5% test split**.

The model is compiled using:

```python
optimizer = "Adam"
loss = "categorical_crossentropy"
metric = "categorical_accuracy"
```

Training is performed using TensorFlow/Keras with TensorBoard logging.

---

# 📈 Evaluation

The notebook evaluates predictions using:

* Multilabel confusion matrix
* Classification accuracy

The recorded test evaluation in the notebook produced an accuracy of:

```text
1.00
```

⚠️ **Important:** the current test split contains only a very small number of samples. Therefore, this result should be treated as an experimental result rather than evidence of production-level generalization.

For a more reliable evaluation, future versions should use:

* A larger dataset
* More participants
* Multiple recording environments
* Separate train/validation/test subjects
* Additional sign classes
* Precision, recall, and F1-score

---

# 📁 Repository Structure

```text
sign-language-detection/
│
├── Action Detection.ipynb    # Complete training and inference notebook
├── action.keras               # Trained Keras model
├── .gitignore                 # Git ignored files
└── README.md                  # Project documentation
```

---

# 🚀 Getting Started

## 1. Clone the Repository

```bash
git clone https://github.com/adarshpoojary17/sign-language-detection.git
cd sign-language-detection
```

## 2. Create a Virtual Environment

### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 3. Install Dependencies

Install the main dependencies:

```bash
pip install tensorflow opencv-python mediapipe numpy matplotlib scikit-learn jupyter
```

> **Note:** the notebook contains an older `sklearn` installation command. Use the official package name `scikit-learn` when installing the dependency.

## 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open:

```text
Action Detection.ipynb
```

---

# ▶️ Running the Project

The notebook contains the complete workflow for:

1. Installing dependencies
2. Initializing MediaPipe Holistic
3. Detecting landmarks
4. Extracting keypoints
5. Creating the dataset
6. Preparing training sequences
7. Building the LSTM model
8. Training the model
9. Evaluating predictions
10. Running real-time webcam detection

Make sure your system has access to a working webcam.

---

# 🎥 Real-Time Detection

The real-time inference pipeline maintains the most recent **30 frames** and passes the sequence to the trained model.

The model generates probabilities for:

```text
hello
thanks
iloveyou
```

A prediction is displayed when the highest probability exceeds the configured confidence threshold.

The notebook currently uses:

```python
threshold = 0.8
```

Press:

```text
Q
```

to exit the webcam window.

---

# 🛠️ Tech Stack

### Programming

* Python

### Computer Vision

* OpenCV
* MediaPipe Holistic

### Machine Learning / Deep Learning

* TensorFlow
* Keras
* LSTM
* Scikit-learn

### Data Processing

* NumPy
* Matplotlib

### Development

* Jupyter Notebook

---

# 🔮 Future Improvements

The current project is a foundation for a more comprehensive sign-language recognition system.

Potential improvements include:

### 🤟 More Sign Classes

Expand beyond:

```text
hello
thanks
iloveyou
```

to support a larger vocabulary.

### 🧑‍🤝‍🧑 Larger and More Diverse Dataset

Collect data from:

* Multiple users
* Different lighting conditions
* Different backgrounds
* Different camera positions
* Different signing speeds

### 🌐 Sign Language Translation

Extend the action classifier into a continuous translation system capable of converting sequences of signs into natural-language sentences.

### 🔊 Text-to-Speech

Add speech synthesis so recognized signs can be converted into spoken language.

```text
Sign → Recognition → Text → Speech
```

### ⚡ Real-Time Optimization

Improve inference performance for:

* Lower-end CPUs
* Mobile devices
* Edge devices

### 🧠 Advanced Models

Experiment with:

* Bidirectional LSTM
* GRU
* CNN-LSTM
* Transformer-based architectures
* Temporal convolutional networks

---

# ⚠️ Limitations

The current implementation has several limitations:

* Only three sign actions are supported.
* The training dataset is relatively small.
* The model is primarily demonstrated through webcam input.
* Generalization to unseen users and environments has not been extensively evaluated.
* The current evaluation uses a very small test split.

Therefore, the project should be considered a **learning, academic, and experimental computer-vision project** rather than a production-ready sign-language translation system.

---

# 🎯 Project Goals

The long-term goal is to develop an accessible computer-vision system capable of recognizing sign-language gestures in real time and eventually translating continuous sign sequences into meaningful language.

```text
                 Computer Vision
                       │
                       ▼
              Hand / Body Tracking
                       │
                       ▼
             Temporal Recognition
                       │
                       ▼
                Sign Detection
                       │
                       ▼
             Language Translation
                       │
                       ▼
                Speech Output
```

---

# 👤 Author

**Adarsh Poojary**

Bachelor of Engineering — Artificial Intelligence & Data Science

**MCT's Rajiv Gandhi Institute of Technology, Mumbai**

### Areas of Interest

```text
Artificial Intelligence
Machine Learning
Deep Learning
Computer Vision
Natural Language Processing
Generative AI
```

---

# ⭐ Project

If you find this project useful or interesting, consider giving the repository a ⭐ **star**.

---

## 📜 License

This project is intended for **academic, educational, and research purposes**.

Add an appropriate open-source license to the repository if you intend to distribute or reuse the project under specific terms.
