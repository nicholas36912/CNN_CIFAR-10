# CNN From Scratch — CIFAR-10

A 2D Convolutional Neural Network built entirely from scratch using NumPy, trained on the CIFAR-10 image classification dataset. No deep learning frameworks are used for the model itself — only NumPy for math and TensorFlow to load the dataset.

---

## What It Does

Classifies 32×32 color images into one of 10 categories (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck) by implementing the full forward and backward pass of a CNN by hand, including:

- Convolutional layers with manual backpropagation
- Max-pooling layers with gradient passthrough
- Fully connected (dense) layers
- ReLU and Softmax activations
- Cross-entropy loss
- Stochastic gradient descent (SGD)

---

## Architecture

```
Input (32 × 32 × 3)
    ↓
Conv Layer 1 — 3 filters, 3×3, ReLU       → (30, 30, 3)
    ↓
Max Pool 1 — 2×2                           → (15, 15, 3)
    ↓
Conv Layer 2 — 6 filters, 3×3, ReLU       → (13, 13, 6)
    ↓
Max Pool 2 — 2×2                           → (6, 6, 6)
    ↓
Flatten                                    → (216,)
    ↓
Dense Layer 1 — 64 units
    ↓
Dense Layer 2 — 10 units
    ↓
Softmax + Cross-Entropy Loss
```

---

## Implementation Details

### Layers

| Class | Description |
|---|---|
| `convolve3d` | 2D convolution over (H, W, C) inputs with configurable filters and kernel size. Includes full backprop for both kernel and input gradients. |
| `maxpool3d` | 2D max pooling over spatial dimensions with channels-last layout. Backward pass routes gradients only through the max-valued position in each pool window. |
| `Layer_Dense` | Standard fully connected layer with weight matrix and bias vector. |
| `Activations` | Static methods for ReLU, Softmax, and their gradients. Softmax backward uses the combined softmax + cross-entropy gradient shortcut. |

### Weight Initialization

All layers use **He initialization** (`sqrt(2 / fan_in)`), which is well-suited for ReLU networks and helps avoid vanishing/exploding gradients at the start of training.

### Training

- **Optimizer:** SGD with learning rate `0.01`, no momentum
- **Batch size:** 1 (online/stochastic updates)
- **Epochs:** 10
- **Training samples:** 1,000 (subset of CIFAR-10)
- **Evaluation:** 100 test images checked after each epoch

---

## Requirements

```
numpy
tensorflow   # used only for dataset loading
matplotlib
```

Install with:

```bash
pip install numpy tensorflow matplotlib
```

---

## Usage

```bash
python 3dbackpropandmaxpool.py
```

Training prints loss and test accuracy after each epoch:

```
Epoch 1, Average Loss: 2.2831
Epoch 1, Test Loss: 2.1954, Test Accuracy: 18.00%
Epoch 2, Average Loss: 2.1044
Epoch 2, Test Loss: 2.0891, Test Accuracy: 23.00%
...
```

---

## Results

With 1,000 training images and 10 epochs, I achieve roughly **20–30% test accuracy**. Random chance on 10 classes is 10%, so the network is genuinely learning image features despite the small dataset and simple optimizer.

A properly trained CNN on the full 50,000-image CIFAR-10 set with this architecture would realistically reach **50–60%** accuracy.

---

## Project Notes

This was built as a learning exercise to understand the internals of CNNs — specifically how convolution, pooling, and backpropagation work at the mathematical and programatic level without the abstraction of a framework doing it for you. The backward pass for convolutional layers is notoriously difficult to derive and implement correctly, which was the core challenge of this project.

The "3D" in the class names refers to the 3-dimensional shape of the input tensors (height × width × channels), not to volumetric 3D convolution as used in video models.
