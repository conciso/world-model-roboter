import numpy as np


class MultiLayerPerceptron:
    """Kleines neuronales Netz in reinem NumPy (tanh, lineare Ausgabe)."""

    def __init__(self, groessen, rng):
        self._W = [rng.normal(0, np.sqrt(1 / i), (i, o)) for i, o in zip(groessen[:-1], groessen[1:])]
        self._b = [np.zeros(o) for o in groessen[1:]]

    def forward(self, x):
        aktivierungen = [x]
        for i, (W, b) in enumerate(zip(self._W, self._b)):
            x = x @ W + b
            if i < len(self._W) - 1:
                x = np.tanh(x)
            aktivierungen.append(x)
        return x, aktivierungen

    def backward(self, aktivierungen, grad):
        gW, gb = [None] * len(self._W), [None] * len(self._W)
        for i in reversed(range(len(self._W))):
            gW[i] = aktivierungen[i].T @ grad
            gb[i] = grad.sum(0)
            if i > 0:
                grad = (grad @ self._W[i].T) * (1 - aktivierungen[i] ** 2)
        return gW + gb

    def parameter(self):
        return self._W + self._b
