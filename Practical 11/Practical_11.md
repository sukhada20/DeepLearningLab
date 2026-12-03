# DL_11 – Convolutional Autoencoder

## Problem Statement
Implement a Convolutional Autoencoder that learns compressed representations of handwritten digit images (MNIST) and reconstructs them from that compressed form.

## Activities Performed
- Loaded and preprocessed the MNIST dataset
- Built an encoder–decoder architecture using convolution, pooling and upsampling layers
- Trained the autoencoder to reproduce its own input
- Extracted a separate encoder model to obtain the compressed representation
- Compared original and reconstructed images
- Saved the trained autoencoder and encoder

## Tech Stack
- Python
- TensorFlow / Keras
- NumPy
- Matplotlib

## Workflow
1. Loaded MNIST (60,000 training / 10,000 test images) and normalized pixels to [0, 1]
2. Added a channel dimension to get shape `(samples, 28, 28, 1)`
3. Built the **encoder**: `Conv2D(32)` → `MaxPooling` (28→14) → `Conv2D(16)` → `MaxPooling` (14→7), giving a `7 × 7 × 16` code
4. Built the **decoder**: `Conv2D(16)` → `UpSampling` (7→14) → `Conv2D(32)` → `UpSampling` (14→28) → `Conv2D(1, Sigmoid)`
5. Compiled with `adam` and `binary_crossentropy`
6. Trained for 10 epochs (batch size 128) using the images as both input and target, with the test set as validation data
7. Plotted training/validation loss and displayed original vs reconstructed digits
8. Created an `Encoder` model to view the compressed feature maps

## Results

**Model size:** 12,193 parameters (about 47.6 KB)

**Training progress:**
| Epoch | Train Loss | Val Loss |
|-------|------------|----------|
| 1     | 0.1229     | 0.0794   |
| 5     | 0.0709     | 0.0700   |
| 10    | 0.0684     | 0.0679   |

Training and validation loss decrease together and stay close, so the autoencoder fits well without overfitting. The `28 × 28` input (784 values) is compressed to a `7 × 7 × 16` code (784 values with 16 feature channels) and reconstructed from it.

## How to Run
```bash
pip install tensorflow numpy matplotlib
jupyter notebook DL_11.ipynb
```

## Author
Sukhada Bhoyar - 23070521033
