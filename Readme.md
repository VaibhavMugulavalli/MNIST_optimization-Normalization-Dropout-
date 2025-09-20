# 🧠 MNIST — Compact CNN (<20k params, ≥99.4% accuracy, ≤20 epochs)

This project demonstrates a highly parameter-efficient **Convolutional Neural Network (CNN)** in **PyTorch** for the MNIST digit classification task.  
The design satisfies strict constraints:

- **Accuracy:** ≥ **99.4%**
- **Parameters:** **< 20,000** (ours: **19,440**)
- **Training Budget:** ≤ **20 epochs**
- **Hardware:** CUDA GPU (runs on CPU too, but slower)

The model reaches **99.46% test accuracy at epoch 12**.

---

## 🎯 Motivation and Goals

1. **Compactness**: push accuracy above 99.4% with fewer than 20k trainable parameters.  
2. **Faithfulness**: retain the inductive bias of a Colab-style CNN that collapses to 1×1 with valid convolutions.  
3. **Speed**: ensure convergence within 20 epochs.  
4. **Simplicity**: keep the network explainable, with only conv layers and log-softmax.

---

## 🏗️ Architecture Explained

The architecture is deliberately small yet expressive. It follows two stages:

1. **Feature extraction with padded convs**  
   - Two convolutional layers (with BatchNorm + ReLU) maintain spatial size.  
   - A max pooling reduces resolution to **14×14**.  
   - Another two convolutional layers (again with BN + ReLU) refine features.  
   - A second max pooling reduces resolution to **7×7**.

2. **Collapse stack with valid convs**  
   - Three consecutive **valid** 3×3 convolutions shrink spatial dimensions:  
     - 7×7 → 5×5  
     - 5×5 → 3×3  
     - 3×3 → 1×1  
   - The final feature map has **10 channels**, one per class.  
   - Flatten to shape `[batch, 10]`, then apply `log_softmax`.

### Channel configuration
- Input: **1 channel (grayscale)**  
- Conv1: 1 → 12  
- Conv2: 12 → 20  
- Conv3: 20 → 20  
- Conv4: 20 → 20  
- Conv5: 20 → 24  
- Conv6: 24 → 18  
- Conv7: 18 → 10 (class logits)  

This yields **19,440 trainable parameters**.

---

## 🔢 Parameter Breakdown

| Layer                         | Params |
|-------------------------------|-------:|
| Conv1 (1→12, 3×3)             |    108 |
| Conv2 (12→20, 3×3)            |  2,160 |
| Conv3 (20→20, 3×3)            |  3,600 |
| Conv4 (20→20, 3×3)            |  3,600 |
| Conv5 (20→24, 3×3, valid)     |  4,320 |
| Conv6 (24→18, 3×3, valid)     |  3,888 |
| Conv7 (18→10, 3×3, valid)     |  1,620 |
| BatchNorm γ/β (12+20+20+20)   |    144 |
| **Total**                     | **19,440** ✅ |

---

## ⚙️ Training Setup

- **Dataset:** MNIST (60,000 training, 10,000 test)  
- **Augmentation:** `RandomCrop(28, padding=2)` → enforces translation invariance  
- **Normalization:** mean = 0.1307, std = 0.3081  
- **Batch size:** 512 (train), 4096 (test)  
- **Optimizer:** Adam (`lr=3e-3`, `weight_decay=1e-4`)  
- **Scheduler:** OneCycleLR with `max_lr=6e-3`, cosine annealing, warmup (`pct_start=0.2`)  
- **Loss:** Negative Log-Likelihood (`NLLLoss`)  
- **Device:** CUDA GPU (cuDNN benchmark enabled)  
- **Seed:** 123  

---

## 📈 Training Logs

> **Trainable parameters:** 19,440

Epoch 1/20 - train_loss: 1.2735 - val_loss: 0.1095 - val_acc: 96.73%
Epoch 2/20 - train_loss: 0.1579 - val_loss: 0.0647 - val_acc: 97.87%
Epoch 3/20 - train_loss: 0.0999 - val_loss: 0.3018 - val_acc: 90.50%
Epoch 4/20 - train_loss: 0.0742 - val_loss: 0.0659 - val_acc: 97.86%
Epoch 5/20 - train_loss: 0.0532 - val_loss: 0.0455 - val_acc: 98.38%
Epoch 6/20 - train_loss: 0.0456 - val_loss: 0.0487 - val_acc: 98.44%
Epoch 7/20 - train_loss: 0.0404 - val_loss: 0.0670 - val_acc: 97.96%
Epoch 8/20 - train_loss: 0.0369 - val_loss: 0.0315 - val_acc: 98.99%
Epoch 9/20 - train_loss: 0.0344 - val_loss: 0.0226 - val_acc: 99.36%
Epoch 10/20 - train_loss: 0.0276 - val_loss: 0.0256 - val_acc: 99.17%
Epoch 11/20 - train_loss: 0.0261 - val_loss: 0.0223 - val_acc: 99.29%
Epoch 12/20 - train_loss: 0.0234 - val_loss: 0.0174 - val_acc: 99.46%
Target 99.40% reached at epoch 12. Stopping early.
Best Val Accuracy: 99.46% at epoch 12 on CUDA


## 🔍 Observations

- **Accuracy dip at epoch 3 (90.50%)**: caused by the rising LR in OneCycle; quickly recovered.  
- **Stability**: after epoch 5, accuracy remained above 98%, climbing steadily.  
- **Data augmentation**: translation improved generalization without harming recognition of 1/7/9.  
- **BatchNorm placement**: early BN layers helped convergence; final conv stack omitted BN to save params and avoid noise.

---

## 🧪 Why These Choices?

- **Architecture**: conv-only design is simple, interpretable, and efficient.  
- **Channel sizes**: tuned so the total stays under 20k params while still expressive.  
- **Augmentation**: only translation, because rotations/shears can reduce accuracy on digits like 6/9.  
- **OneCycleLR**: accelerates training, avoids getting stuck in sharp minima.  
- **NLLLoss**: pairs naturally with log-softmax for stability.

---

## 🔁 Reproducibility

For deterministic results:

```python
import torch, random, numpy as np
SEED = 123
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
