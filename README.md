# CIFAR-10 Image Classification with PyTorch

This project implements a Convolutional Neural Network (CNN) for image classification using the CIFAR-10 dataset. The goal is to achieve 85% accuracy while keeping the total model parameters under 200K.

## Project Overview

The project uses PyTorch to build and train CNNs for classifying images from the CIFAR-10 dataset. The implementation focuses on efficient model architecture design and optimization techniques to achieve high accuracy with a constrained parameter budget.

## Dataset

The [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) dataset consists of:
- 60,000 32x32 color images
- 10 different classes
- 50,000 training images and 10,000 test images
- Classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, and truck

## Model Evolution

### Iteration 1: Basic CNN Architecture

**Target:**
- Establish baseline performance
- Set up basic model architecture with conventional CNN design

**Implementation:**
- Used standard CNN blocks with Conv2D, BatchNorm, and MaxPooling
- Architecture:
  - Input → Conv(32) → Conv(64) → MaxPool → Conv(128) → MaxPool → Conv(256) → MaxPool → GAP → FC(10)
- Training:
  - SGD optimizer with momentum (0.9)
  - Learning rate: 0.05 with MultiStepLR scheduler
  - Weight decay: 5e-4
  - Batch size: 128
  - Basic data augmentation

**Analysis & Areas for Improvement:**
- Model relies heavily on MaxPooling for dimensionality reduction
- Traditional architecture with room for modern optimization
- Potential for more aggressive data augmentation

### Iteration 2: Optimized Architecture

**Target:**
- Improve model efficiency
- Replace MaxPooling with strided convolutions
- Enhance training process

**Implementation:**
- Introduced Depthwise Separable Convolutions for parameter efficiency
- Architecture highlights:
  - Added dilated convolutions for larger receptive field
  - Replaced MaxPool with strided convolutions
  - Used SiLU (Swish) activation function
  - Added dropout for regularization
- Training improvements:
  - OneCycleLR scheduler for better convergence
  - Enhanced data augmentation using Albumentations
  - Adjusted weight decay to 1e-4
  - Cycle momentum for optimization

**Analysis:**
- More parameter-efficient architecture with modern components
- Better regularization through architectural choices
- Improved training dynamics with cyclical learning rates
- Enhanced data augmentation strategy for better generalization

## Key Features
- PyTorch implementation
- Multiple model iterations with progressive improvements
- Efficient CNN architectures
- Advanced training techniques
- Comprehensive visualization of training metrics

## Project Structure
- `model_1.py`: First iteration CNN implementation
- `model_2.py`: Optimized CNN with modern architecture
- `train.py`, `train_2.py`: Training utilities and functions
- `test.py`: Testing and evaluation functions
- `run_train_test1.ipynb`, `run_train_test2.ipynb`: Training notebooks with experiments and results
