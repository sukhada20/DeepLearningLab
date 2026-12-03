# DL_7 – Dog Breed Classification using Transfer Learning

## Problem Statement
Classify dog images into 120 breeds by applying transfer learning with a pretrained MobileNetV2 model, followed by fine-tuning, instead of training a CNN from scratch.

## Activities Performed
- Downloaded and extracted the Stanford Dogs dataset (120 breeds)
- Created training and validation image generators with an 80/20 split
- Loaded MobileNetV2 pretrained on ImageNet and froze its layers
- Added a custom classification head on top of the base model
- Trained the head, evaluated it, then fine-tuned the last 20 layers of the base model
- Plotted accuracy/loss curves and visualized predictions on validation images

## Tech Stack
- Python
- TensorFlow / Keras (MobileNetV2, `ImageDataGenerator`)
- NumPy
- Matplotlib
- Google Colab

## Workflow
1. Downloaded `images.tar` from the Stanford Dogs dataset and extracted it
2. Created generators with `rescale=1./255`, `validation_split=0.2`, image size `224 × 224`, batch size 32
3. Loaded `MobileNetV2(weights="imagenet", include_top=False)` and set `trainable = False`
4. Built the model: `MobileNetV2` → `GlobalAveragePooling2D` → `Dense(128, ReLU)` → `Dropout(0.3)` → `Dense(120, Softmax)`
5. Compiled with `adam` and `categorical_crossentropy`, then trained for 5 epochs
6. Fine-tuned: unfroze the base model but kept all except the last 20 layers frozen, recompiled with learning rate `0.0001`, and trained for 2 more epochs
7. Evaluated on the validation set and plotted accuracy, loss and sample predictions

## Results

**Dataset:**
| Item | Value |
|------|-------|
| Classes (breeds) | 120 |
| Training images | 16,508 |
| Validation images | 4,072 |

**Model size:**
| Parameters | Count |
|------------|-------|
| Total | 2,437,432 |
| Trainable (frozen base) | 179,448 |
| Non-trainable | 2,257,984 |

**Accuracy:**
| Stage | Train Accuracy | Val Accuracy | Val Loss |
|-------|----------------|--------------|----------|
| Transfer learning (5 epochs) | 0.7862 | 0.7461 (74.61%) | 0.8373 |
| After fine-tuning (+2 epochs) | 0.8114 | 0.7340 (73.40%) | 0.8866 |

Fine-tuning raised training accuracy but slightly lowered validation accuracy, which suggests the model started to overfit. A lower learning rate, data augmentation or more epochs with early stopping could help.

## How to Run
```bash
pip install tensorflow matplotlib numpy
jupyter notebook DL_7.ipynb
```
> The notebook was run on Google Colab (paths use `/content/`). It downloads the dataset (several hundred MB) and training is slow without a GPU.

## Author
Sukhada Bhoyar - 23070521033
