# DL_6 – Handwritten Digit Recognition using CNN

## Problem Statement
Build and train a Convolutional Neural Network (CNN) to recognize handwritten digits (0–9) from the MNIST dataset, and evaluate how well it classifies unseen images.

## Activities Performed
- Loaded the MNIST dataset (60,000 training and 10,000 test images) directly from Keras
- Normalized pixel values to the range [0, 1] and reshaped images to `28 × 28 × 1` for the CNN
- Built a Sequential CNN with two convolution + max-pooling blocks and a dense classifier
- Compiled the model with the Adam optimizer and sparse categorical cross-entropy loss
- Trained the model with a 10% validation split and evaluated it on the test set
- Visualized predictions on the first 10 test images

## Tech Stack
- Python
- TensorFlow / Keras
- Matplotlib

## Workflow
1. Imported libraries and loaded the MNIST dataset
2. Normalized pixel values (`/ 255.0`) and reshaped to `(-1, 28, 28, 1)`
3. Built the CNN:
   - `Conv2D(32, 3×3, ReLU)` → `MaxPooling2D(2×2)`
   - `Conv2D(64, 3×3, ReLU)` → `MaxPooling2D(2×2)`
   - `Flatten` → `Dense(64, ReLU)` → `Dense(10, Softmax)`
4. Compiled with `adam` optimizer, `sparse_categorical_crossentropy` loss and `accuracy` metric
5. Trained for 5 epochs with `validation_split=0.1`
6. Evaluated on the test set and plotted predicted digits for 10 test images

## Results

**Training progress:**

| Epoch | Train Accuracy | Val Accuracy | Val Loss |
|-------|----------------|--------------|----------|
| 1     | 0.9555         | 0.9822       | 0.0582   |
| 2     | 0.9844         | 0.9875       | 0.0410   |
| 3     | 0.9895         | 0.9908       | 0.0332   |
| 4     | 0.9914         | 0.9905       | 0.0365   |
| 5     | 0.9942         | 0.9882       | 0.0435   |

**Test Performance:**
| Metric        | Value  |
|---------------|--------|
| Test Accuracy | 0.9893 (98.93%) |
| Test Loss     | 0.0320 |

The CNN reaches about 99% accuracy within a few epochs. Validation loss starts rising slightly after epoch 3, so training for more epochs would likely need early stopping or dropout.

## How to Run
```bash
pip install tensorflow matplotlib
jupyter notebook DL_6.ipynb
```

## Author
Sukhada Bhoyar - 23070521033
