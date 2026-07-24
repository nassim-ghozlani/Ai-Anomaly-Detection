# AI Anomaly Detection — Network Intrusion Detection with XGBoost & Autoencoders

Machine learning and deep learning approaches for **anomaly detection on network packet data**, using the [NSL-KDD dataset](https://www.unb.ca/cic/datasets/nsl.html). The project applies both a **supervised** classifier (GPU-accelerated XGBoost) and an **unsupervised** deep learning model (autoencoder neural network) to detect malicious network traffic.

This work is based on the assessment from NVIDIA's Deep Learning Institute (DLI) anomaly detection course.

## Overview

The notebook walks through a full anomaly-detection pipeline:

1. **Data loading & preprocessing** — one-hot encoding of categorical features, scaling numeric features with `MinMaxScaler`, label encoding, and train/test splitting.
2. **Supervised model (XGBoost)** — a multi-class, GPU-accelerated XGBoost classifier trained to categorize network packets, evaluated with an accuracy score and a confusion matrix (target: >95% accuracy).
3. **Unsupervised model (Autoencoder)** — a Keras/TensorFlow autoencoder trained to reconstruct normal traffic. Packets with high reconstruction error (MSE) are flagged as anomalies, with an optimal threshold chosen from the ROC/AUC curve (target: >90% accuracy).

## Dataset

This project uses the **NSL-KDD** dataset (`KDDTrain+_20Percent.txt`) published by the University of New Brunswick. It improves on the original KDD Cup 1999 dataset by removing redundant/duplicate records and rebalancing class difficulty.

The dataset is **not included** in this repository. Download it from the [UNB CIC NSL-KDD page](https://www.unb.ca/cic/datasets/nsl.html) and place it at:

```
data/KDDTrain+_20Percent.txt
```

## Getting Started

### Prerequisites

- Python 3.8+
- A CUDA-capable GPU is recommended (the XGBoost model uses GPU acceleration; adjust `tree_method`/`device` parameters for CPU-only runs).

### Installation

```bash
git clone https://github.com/<your-username>/ai-anomaly-detection.git
cd ai-anomaly-detection
pip install -r requirements.txt
```

### Running

```bash
jupyter notebook "Ai Anomaly Detection.ipynb"
```

Then run the cells top to bottom.

## Project Structure

```
.
├── Ai Anomaly Detection.ipynb   # Main notebook
├── data/                        # NSL-KDD data (not tracked — download separately)
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## Notes

- The original notebook references an `assessment` grading module and `images/` assets provided by the NVIDIA DLI course environment. These are **not** part of this repository. The cells that call `assessment.run_assessment(...)` and display course branding will not run outside the DLI platform and can be removed or ignored.
- The `data/` and `images/` folders are git-ignored by default.

## License

The original code is derived from NVIDIA Deep Learning Institute course material. See [LICENSE](LICENSE) for the terms applied to modifications and additions in this repository, and respect NVIDIA's original course terms for the derived portions.
