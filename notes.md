# Experiment Notes – SimpleCNN on CIFAR-10

## 1. Overview

This experiment trains a small convolutional neural network (`SimpleCNN`) on CIFAR-10 using:

- Loss: `CrossEntropyLoss`
- Optimizer: `Adam`
- Learning rate: 0.001
- Batch size: 64
- Epochs: 2
- Device: CPU

Model weights saved to: `simple_cnn.pth`

---

## 2. Model Architecture

### Input
- 3 × 32 × 32 RGB images (CIFAR-10)

### Architecture

Feature Extractor:
- Conv2d(3 → 16, kernel=3, padding=1)
- ReLU
- MaxPool(2) → 32x32 → 16x16
- Conv2d(16 → 32, kernel=3, padding=1)
- ReLU
- MaxPool(2) → 16x16 → 8x8

Classifier:
- Flatten (32 × 8 × 8 = 2048 features)
- Linear(2048 → 64)
- ReLU
- Linear(64 → 10)

Output:
- 10 raw logits (one per class)
- No softmax applied in model (handled by CrossEntropyLoss)

---

## 3. Training Setup

Dataset:
- CIFAR-10
- 50,000 training images
- 10,000 test images

Batch size:
- 64

Batches per epoch:
- 50000 / 64 ≈ 782 batches

Optimizer:
- Adam (adaptive learning rate method)

Loss:
- CrossEntropyLoss
  - Combines LogSoftmax + NLLLoss
  - Expects raw logits

---

## 4. Training Results

### Epoch 1

Train Loss: 1.4812  
Test Loss:  1.2097  
Test Accuracy: 57.91%

Observations:
- Model learns quickly during first epoch.
- Loss drops significantly during early batches.
- Test accuracy already far above random baseline (10%).
- No sign of instability.

---

### Epoch 2

Train Loss: 1.1455  
Test Loss:  1.0953  
Test Accuracy: 61.77%

Observations:
- Train loss decreased from 1.48 → 1.15
- Test loss decreased from 1.21 → 1.09
- Test accuracy improved from 57.9% → 61.8%

This indicates:
- Learning is progressing correctly.
- Generalization is improving.
- No overfitting yet.

---

## 5. Interpretation of Loss Values

For CIFAR-10:

- Random guessing gives loss ≈ 2.30  
  (since -log(1/10) ≈ 2.30)

Our results:
- Epoch 1 test loss ≈ 1.21
- Epoch 2 test loss ≈ 1.09

This means the model is assigning significantly higher probability to correct classes than random.

Loss ≈ 1.09 suggests the model is moderately confident but not yet sharp.

---

## 6. Generalization Behavior

Notable observation:

Test loss < Train loss

Possible reasons:
- Evaluation mode disables training randomness.
- No dropout in this architecture.
- Dataset difficulty variation.
- Regularization effects from optimizer dynamics.

This is normal and not concerning.

---

## 7. Performance Context

After only 2 epochs:

Accuracy ≈ 62%

For CIFAR-10:
- Random: 10%
- Small CNN (few epochs): 55–70%
- Well-tuned CNN: 75–85%
- Deep ResNet models: 90%+

Conclusion:
The model is learning properly and behaving as expected for its size and training duration.

---

## 8. Signs of Correct Training Pipeline

The following are functioning correctly:

- Forward pass produces logits
- CrossEntropyLoss works with logits
- Backpropagation computes gradients
- Optimizer updates weights
- Training loss decreases
- Test loss decreases
- Accuracy increases

No exploding gradients.
No training divergence.
No obvious implementation bugs.

---

## 9. What Would Indicate Problems?

Overfitting would look like:
- Train loss decreasing
- Test loss increasing

Underfitting would look like:
- Both losses high and not decreasing
- Accuracy stuck near random

Neither is observed.

---

## 10. Next Possible Improvements

If continuing this experiment:

1. Train for more epochs (e.g., 20)
2. Add data augmentation (random crop, horizontal flip)
3. Add BatchNorm
4. Increase channel depth (e.g., 32 → 64)
5. Add learning rate scheduling
6. Train on GPU for speed

Expected improvement with more epochs alone:
~70%+ accuracy likely achievable.

---

## 11. Final Summary

This experiment successfully demonstrates:

- Correct CNN implementation
- Proper use of CrossEntropyLoss with logits
- Working training loop
- Reasonable generalization
- Stable optimization

Final metrics after 2 epochs:

Train Loss: 1.1455  
Test Loss:  1.0953  
Test Accuracy: 61.77%

Status: Healthy training run. No issues detected.
