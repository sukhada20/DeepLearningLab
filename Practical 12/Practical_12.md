# DL_12 – Generative Adversarial Network (GAN)

## Problem Statement
Develop a Generative Adversarial Network (GAN) that generates synthetic handwritten digit images resembling the MNIST dataset.

## Activities Performed
- Loaded the MNIST dataset and scaled pixel values to [-1, 1]
- Implemented a Generator and a Discriminator network
- Combined them into a GAN with the Discriminator frozen during Generator training
- Wrote a custom adversarial training loop
- Visualized generated images and plotted the Generator/Discriminator losses
- Saved the trained Generator

## Tech Stack
- Python
- TensorFlow / Keras
- NumPy
- Matplotlib

## Workflow
1. Loaded MNIST training images and normalized them to [-1, 1] (matching the Generator's `tanh` output)
2. Set the latent (noise) dimension to 100, batch size to 128 and epochs to 30
3. Built the **Generator**: `Dense(256)` → `Dense(512)` → `Dense(1024)` (each with `LeakyReLU(0.2)` and `BatchNormalization`) → `Dense(784, tanh)` → `Reshape(28, 28, 1)`
4. Built the **Discriminator**: `Flatten` → `Dense(512)` → `Dense(256)` (each with `LeakyReLU(0.2)` and `Dropout(0.3)`) → `Dense(1, Sigmoid)`
5. Compiled both with `Adam(learning_rate=0.0002, beta_1=0.5)` and `binary_crossentropy`
6. Stacked Generator + Discriminator into a combined GAN (Discriminator set to non-trainable)
7. In each batch: trained the Discriminator on real images (label 1) and generated images (label 0), then trained the Generator through the GAN to make fakes labelled as real
8. Generated 25 images from random noise, plotted the loss curves and saved the Generator as `mnist_gan_generator.keras`

## Results

**Model size:**
| Network | Parameters |
|---------|------------|
| Generator | 1,493,520 |
| Discriminator | 533,505 |

**Training losses:**
| Epoch | Discriminator Loss | Generator Loss |
|-------|--------------------|----------------|
| 1     | 2.0390 | 0.1811 |
| 10    | 4.7439 | 0.0081 |
| 20    | 5.6130 | 0.0040 |
| 30    | 6.3569 | 0.0027 |

**Observation:** the 25 generated images after 30 epochs are noise-like patterns and do not yet look like digits. The Discriminator loss keeps increasing while the Generator loss falls towards zero, which is not the healthy, balanced adversarial behaviour expected from a GAN. Keras also warned that the combined GAN model "does not have any trainable weights", so the Generator may not be updating during the combined training step. Checking how `trainable` is set for the Discriminator and Generator in the combined model is the first thing to investigate.

## How to Run
```bash
pip install tensorflow numpy matplotlib
jupyter notebook DL_12.ipynb
```

## Author
Sukhada Bhoyar - 23070521033
