# Hand Gesture Recognition with Deep Learning

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow%2FKeras-orange)
![PyTorch](https://img.shields.io/badge/PyTorch-red)
![Task](https://img.shields.io/badge/Task-Image%20Classification-green)

A comparison of four CNN architectures on the same hand-gesture classification task: **VGG-19 (trained from scratch)**, **MobileNetV2**, **Inception v1 (GoogLeNet)** and **ResNet-50**, the last three using transfer learning. All models are evaluated with accuracy, per-class precision/recall/F1, confusion matrices and one-vs-rest ROC/AUC.

> University team project (Neural Networks & Deep Learning course).

## Dataset

[LeapGestRecog](https://www.kaggle.com/datasets/gti-upm/leapgestrecog) from Kaggle: 20,000 near-infrared, single-channel images of 10 hand gestures (palm, fist, thumb, index, OK, palm moved, C, down, ...) captured with a Leap Motion sensor. Grayscale images are converted to 3 channels where a pretrained backbone needs RGB input.

The dataset is not included in this repository. The notebooks download it through the Kaggle API.

## Results

| Model | Framework | Approach | Test samples | Result |
|---|---|---|---|---|
| **VGG-19** | TensorFlow / Keras | Trained from scratch | 3,000 | **99.97 % accuracy**, AUC 1.000 |
| **MobileNetV2** | TensorFlow / Keras | Frozen base, then fine-tuning | 3,000 | **about 99 % accuracy**, AUC 0.9999 |
| **Inception v1** | PyTorch | ImageNet weights, final FC layer retrained | 4,000 | **98.60 % accuracy** |
| **ResNet-50** | TensorFlow / Keras | Head training, then fine-tuning top 40 layers | 2,000 | **90.7 % validation accuracy**, mean AUC 0.996 |

Notes on reading the numbers:

- Each notebook uses its own split (listed above), so results are indicative rather than a strictly controlled benchmark.
- ResNet-50 was the weakest model here. Training and validation curves diverge after fine-tuning (see below), a sign of overfitting. The notebook shows one class (`09_c`) with low precision.
- LeapGestRecog is a clean, controlled dataset, and near-perfect scores are common on it. They should not be read as real-world robustness.

<p align="center">
  <img src="docs/images/mobilenetv2_training_curves.png" width="48%" alt="MobileNetV2 training curves">
  <img src="docs/images/resnet50_training_history.png" width="48%" alt="ResNet-50 training history with fine-tuning phase">
</p>

## Repository structure

```
notebooks/
  vgg19_from_scratch.ipynb
  mobilenetv2_transfer_learning.ipynb
  inception_v1_googlenet.ipynb
  resnet50_transfer_learning.ipynb
docs/
  inception_v1_presentation.html   # reveal.js slides walking through the Inception v1 pipeline
  images/
requirements.txt
```

## Techniques covered

- Transfer learning with a frozen backbone, then staged fine-tuning
- Data augmentation (flips, rotations, colour jitter) and grayscale-to-RGB handling
- Callbacks: `EarlyStopping`, `ReduceLROnPlateau`, `ModelCheckpoint`
- Evaluation: confusion matrix, classification report, one-vs-rest ROC and AUC
- The same task implemented in both Keras and PyTorch

## How to run

The notebooks were developed on Google Colab with a GPU and expect Google Drive and a Kaggle API key.

1. Open a notebook in Colab (or locally after `pip install -r requirements.txt`).
2. Add your Kaggle credentials (`kaggle.json`) when prompted.
3. Run all cells. The dataset is downloaded and reorganised into class folders automatically.

Trained weights are not committed (`*.h5` is git-ignored).
