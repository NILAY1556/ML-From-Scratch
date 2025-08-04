from __future__ import division
import numpy as np
from mlfromscratch.utils import accuracy_score
from mlfromscratch.deep_learning.activation_functions import Sigmoid

class Loss(object):
    def loss(self, y_true, y_pred):
        return NotImplementedError()

    def gradient(self, y, y_pred):
        raise NotImplementedError()

    def acc(self, y, y_pred):
        return 0

class SquareLoss(Loss):
    def __init__(self): pass

    def loss(self, y, y_pred):
        return 0.5 * np.power((y - y_pred), 2)

    def gradient(self, y, y_pred):
        return -(y - y_pred)

class CrossEntropy(Loss):
    """Binary cross-entropy (per-output), suitable for sigmoid outputs or multi-label.
    Kept for backward compatibility with existing examples that use Sigmoid outputs.
    """
    def __init__(self): pass

    def loss(self, y, p):
        # Avoid division by zero
        p = np.clip(p, 1e-15, 1 - 1e-15)
        return - y * np.log(p) - (1 - y) * np.log(1 - p)

    def acc(self, y, p):
        return accuracy_score(np.argmax(y, axis=1), np.argmax(p, axis=1))

    def gradient(self, y, p):
        # Avoid division by zero
        p = np.clip(p, 1e-15, 1 - 1e-15)
        return - (y / p) + (1 - y) / (1 - p)

class BinaryCrossEntropy(CrossEntropy):
    """Alias for clarity. Same as CrossEntropy above."""
    pass

class CategoricalCrossEntropy(Loss):
    """Categorical cross-entropy for softmax outputs with one-hot labels.
    Loss per-sample: L = -sum_k y_k log p_k
    Gradient wrt logits when used with softmax can be simplified to (p - y).
    In our network we pass (p - y) into the softmax Activation which is set to pass-through.
    """
    def __init__(self): pass

    def loss(self, y, p):
        p = np.clip(p, 1e-15, 1 - 1e-15)
        # Return per-sample losses (batch,)
        return -np.sum(y * np.log(p), axis=1)

    def acc(self, y, p):
        return accuracy_score(np.argmax(y, axis=1), np.argmax(p, axis=1))

    def gradient(self, y, p):
        # When paired with softmax, the gradient wrt logits is (p - y)
        return p - y

