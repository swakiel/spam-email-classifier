import numpy as np
from model import init_matrices, forward_prop
from utils import one_hot, get_predictions, accuracy
from config import *

def back_prop(Y, X, A3, W3, A2, Z2, W2, A1, Z1):
    m = Y.size
    Y_oh = one_hot(Y)

    dZ3 = A3 - Y_oh
    dW3 = (1/m) * dZ3 @ A2.T
    dB3 = (1/m) * np.sum(dZ3, axis=1, keepdims=True)

    dZ2 = W3.T @ dZ3 * (Z2 > 0)
    dW2 = (1/m) * dZ2 @ A1.T
    dB2 = (1/m) * np.sum(dZ2, axis=1, keepdims=True)

    dZ1 = W2.T @ dZ2 * (Z1 > 0)
    dW1 = (1/m) * dZ1 @ X.T
    dB1 = (1/m) * np.sum(dZ1, axis=1, keepdims=True)

    return dW1, dB1, dW2, dB2, dW3, dB3


def train(X, Y, X_val, Y_val):
    np.random.seed(RANDOM_SEED)

    W1, b1, W2, b2, W3, b3 = init_matrices()
    best_acc = 0
    patience_counter = 0

    for epoch in range(MAX_EPOCHS):
        Z1, A1, Z2, A2, Z3, A3 = forward_prop(W1, b1, W2, b2, W3, b3, X)
        dW1, dB1, dW2, dB2, dW3, dB3 = back_prop(
            Y, X, A3, W3, A2, Z2, W2, A1, Z1
        )

        W1 -= LEARNING_RATE * dW1
        b1 -= LEARNING_RATE * dB1
        W2 -= LEARNING_RATE * dW2
        b2 -= LEARNING_RATE * dB2
        W3 -= LEARNING_RATE * dW3
        b3 -= LEARNING_RATE * dB3

        val_preds = get_predictions(
            forward_prop(W1, b1, W2, b2, W3, b3, X_val)[-1]
        )
        val_acc = accuracy(val_preds, Y_val)

        if val_acc > best_acc:
            best_acc = val_acc
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= PATIENCE:
            print(f"Early stopping at epoch {epoch}")
            break

        if epoch % 50 == 0:
            print(f"Epoch {epoch} — Validation accuracy: {val_acc:.4f}")

    return W1, b1, W2, b2, W3, b3


if __name__ == "__main__":
    print("Loading data...")

    train_data = np.loadtxt("data/training_spam.csv", delimiter=",").astype(int)
    test_data = np.loadtxt("data/testing_spam.csv", delimiter=",").astype(int)

    Y_train = train_data[:, 0]
    X_train = train_data[:, 1:].T

    Y_test = test_data[:, 0]
    X_test = test_data[:, 1:].T

    print("Starting training...")
    W1, b1, W2, b2, W3, b3 = train(X_train, Y_train, X_test, Y_test)

    # Final evaluation
    _, _, _, _, _, A3 = forward_prop(W1, b1, W2, b2, W3, b3, X_test)
    preds = get_predictions(A3)
    final_acc = accuracy(preds, Y_test)

    print(f"Final test accuracy: {final_acc:.4f}")

    # Save model
    np.savez(
        "models/model_params.npz",
        W1=W1, b1=b1,
        W2=W2, b2=b2,
        W3=W3, b3=b3
    )

    print("Model saved to models/model_params.npz")
