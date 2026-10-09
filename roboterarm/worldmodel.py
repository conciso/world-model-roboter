import numpy as np

from .multilayerperceptron import MultiLayerPerceptron


class WorldModel:
    """Lernt: (Zustand, Aktion) -> Änderung des Zustands in 50 ms."""

    def __init__(self, rng):
        self._netz = MultiLayerPerceptron([8, 128, 128, 4], rng)
        self._x_mu = self._x_sd = self._y_mu = self._y_sd = None

    @staticmethod
    def merkmale(zustand, aktion):
        """Winkel als sin/cos, damit 0 und 2*pi für das Netz gleich aussehen."""
        q, dq = zustand[..., :2], zustand[..., 2:]
        return np.concatenate([np.sin(q), np.cos(q), dq, np.clip(aktion, -1, 1)], axis=-1)

    def trainieren(self, zustaende, aktionen, naechste, rng, epochen=120, batch=256, lr=2e-3):
        X = self.merkmale(zustaende, aktionen)
        Y = naechste - zustaende
        self._x_mu, self._x_sd = X.mean(0), X.std(0) + 1e-8
        self._y_mu, self._y_sd = Y.mean(0), Y.std(0) + 1e-8
        Xn, Yn = (X - self._x_mu) / self._x_sd, (Y - self._y_mu) / self._y_sd

        # Adam-Optimierer
        params = self._netz.parameter()
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        schritt = 0
        for epoche in range(epochen):
            perm = rng.permutation(len(Xn))
            for start in range(0, len(Xn), batch):
                idx = perm[start : start + batch]
                vorhersage, akt = self._netz.forward(Xn[idx])
                grads = self._netz.backward(akt, 2 * (vorhersage - Yn[idx]) / len(idx))
                schritt += 1
                for p, g, mi, vi in zip(params, grads, m, v):
                    mi *= 0.9
                    mi += 0.1 * g
                    vi *= 0.999
                    vi += 0.001 * g * g
                    p -= lr * (mi / (1 - 0.9**schritt)) / (np.sqrt(vi / (1 - 0.999**schritt)) + 1e-8)
            if epoche % 30 == 0 or epoche == epochen - 1:
                mse = ((self._netz.forward(Xn)[0] - Yn) ** 2).mean()
                print(f"   Epoche {epoche:3d}  Fehler (normiert): {mse:.4f}")

    def vorhersage(self, zustand, aktion):
        x = (self.merkmale(zustand, aktion) - self._x_mu) / self._x_sd
        return zustand + self._netz.forward(x)[0] * self._y_sd + self._y_mu
