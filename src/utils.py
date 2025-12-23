import numpy as np

def one_hot(Y, num_classes=2):
    one_hot_Y = np.zeros((Y.size, num_classes))
    one_hot_Y[np.arange(Y.size), Y] = 1
    return one_hot_Y.T


def get_predictions(A3):
    return np.argmax(A3, axis=0)


def accuracy(preds, Y):
    return np.mean(preds == Y)
