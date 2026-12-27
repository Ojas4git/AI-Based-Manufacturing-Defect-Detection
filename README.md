<div align="center">

# 🔍 AI-Based Manufacturing Defect Detection

**Classifying steel surface defects with a Convolutional Neural Network**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.19-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://ai-based-manufacturing-defect-detection-ai.streamlit.app/)

### [🚀 Try the live demo](https://ai-based-manufacturing-defect-detection-ai.streamlit.app/)

<img src="assets/app-preview.png" alt="Home screen of the defect detection app" width="850">

</div>

---

## 📌 Overview

This app identifies surface defects in steel sheets. Upload an image and a CNN trained on the **NEU Surface Defect Database (NEU-DET)** assigns it to one of six defect classes.

## ✨ Features

| | Feature | What it does |
|:-:|---|---|
| 🔬 | **Instant classification** | Scores all six defect types |
| 🔥 | **Grad-CAM heatmap** | Shows which areas influenced the prediction |
| 📂 | **Batch upload** | Inspects several images at once |
| 🚦 | **Confidence flags** | Marks predictions under 70% for manual review |
| 📄 | **CSV report** | Downloads the inspection results |
| 📊 | **Performance view** | Per-class recall and confusion matrix |

## 🏭 Defect classes

| Class | Description |
|---|---|
| 🕸️ Crazing | Fine surface cracks |
| 🪨 Inclusion | Foreign material trapped in steel |
| 🧩 Patches | Irregular patch-like defects |
| 🕳️ Pitted Surface | Small pits on the surface |
| 🔥 Rolled-in Scale | Oxide scale rolled into the surface |
| ✂️ Scratches | Linear surface scratches |

## 🧠 How it works

```mermaid
flowchart LR
    A[Steel image] --> B[Resize to 224×224<br>scale to 0-1]
    B --> C[Conv2D<br>32 filters, 3×3]
    C --> D[Max pooling<br>2×2]
    D --> E[Flatten]
    E --> F[Dense 128<br>ReLU]
    F --> G[Softmax<br>6 classes]
```

**Training:** Adam optimiser, sparse categorical cross-entropy, 10 epochs, batch size 32. The 1,440 images (240 per class) were split 80/20 into 1,152 for training and 288 for validation.

## 📊 Results

**Validation accuracy: 83.3%**

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Crazing | 0.93 | 0.81 | 0.87 |
| Inclusion | 0.63 | 0.85 | 0.73 |
| Patches | 0.83 | 0.90 | 0.86 |
| Pitted Surface | 0.88 | 0.90 | 0.89 |
| Rolled-in Scale | 0.96 | 1.00 | 0.98 |
| Scratches | 0.87 | 0.54 | 0.67 |

> **Main weakness:** 21 of 48 scratch images were classified as inclusion.

### Limitations

- Results come from a validation split, not a separate unseen test set.
- There is no "defect-free" class, so every image receives one of the six labels.
- This is an educational project and is not validated for production inspection.

## 🚀 Run it locally

```bash
git clone https://github.com/Ojas4git/AI-Based-Manufacturing-Defect-Detection.git
cd AI-Based-Manufacturing-Defect-Detection
pip install -r requirements.txt
streamlit run app.py
```

Use Python 3.11. The trained model downloads from Google Drive on first use.

## 📂 Project structure

```text
AI-Based-Manufacturing-Defect-Detection/
├── .streamlit/
│   └── config.toml
├── assets/
│   └── app-preview.png
├── app.py
├── requirements.txt
├── runtime.txt
├── AI-Based Manufacturing Defect Detection using Deep Learning.ipynb
└── README.md
```

## 🛠️ Tech stack

Python · TensorFlow / Keras · Streamlit · NumPy · Pandas · Pillow · OpenCV · scikit-learn · gdown

## 🔮 Future improvements

- [ ] Transfer learning with EfficientNet or ResNet
- [ ] Data augmentation, especially to separate scratches from inclusions
- [ ] A separate test set
- [ ] A "defect-free" class
- [ ] REST API deployment

---

<div align="center">

**Ojas Savkar** · Mechanical Engineering Undergraduate · AI & Deep Learning

[GitHub](https://github.com/Ojas4git)

⭐ If you found this project useful, consider giving it a star.

</div>
