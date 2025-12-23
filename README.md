# Spam Email Classification using a Neural Network from Scratch

This project implements a fully-connected neural network for binary spam classification
**without using any machine learning libraries** (e.g. PyTorch, TensorFlow, scikit-learn).

The aim of the project was to gain a deep understanding of the mechanics of supervised
learning, including forward propagation, backpropagation, gradient-based optimisation,
and overfitting control.

---

## Approach

The model is a feedforward neural network with the following architecture:

- Input layer: 54 features
- Hidden layer 1: 30 neurons (ReLU)
- Hidden layer 2: 10 neurons (ReLU)
- Output layer: 2 neurons (softmax)

Training is performed using mini-batch gradient descent with cross-entropy loss.
Early stopping is used to prevent overfitting based on validation accuracy.

---

## Key Implementation Details

- Manual implementation of forward and backward propagation
- ReLU activations and softmax output with numerical stabilisation
- One-hot encoding of labels
- Early stopping with configurable patience
- Reproducible experiments via fixed random seed
- Model parameters saved to disk for reuse

---

## Results

The model achieves the following performance on held-out test data:

- **Test accuracy: 91.6%**

Training converges smoothly and early stopping typically triggers after ~200–300 epochs,
indicating good generalisation without overfitting.

---

## Running the Code

From the project root:

```bash
python src/train.py
