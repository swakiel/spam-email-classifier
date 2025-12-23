import numpy as np
from config import INPUT_DIM, HIDDEN_1, HIDDEN_2, OUTPUT_DIM

def init_matrices():
    W1 = np.random.rand(HIDDEN_1, INPUT_DIM) - 0.5
    b1 = np.random.rand(HIDDEN_1, 1) - 0.5
    W2 = np.random.rand(HIDDEN_2, HIDDEN_1) - 0.5
    b2 = np.random.rand(HIDDEN_2, 1) - 0.5
    W3 = np.random.rand(OUTPUT_DIM, HIDDEN_2) - 0.5
    b3 = np.random.rand(OUTPUT_DIM, 1) - 0.5
    return W1, b1, W2, b2, W3, b3


def relu(Z):
    return np.maximum(0, Z)


def softmax(Z):
    Z = Z - np.max(Z, axis=0, keepdims=True)
    exp_Z = np.exp(Z)
    return exp_Z / np.sum(exp_Z, axis=0, keepdims=True)


def forward_prop(W1, b1, W2, b2, W3, b3, X):
    Z1 = W1 @ X + b1
    A1 = relu(Z1)

    Z2 = W2 @ A1 + b2
    A2 = relu(Z2)

    Z3 = W3 @ A2 + b3
    A3 = softmax(Z3)

    return Z1, A1, Z2, A2, Z3, A3
