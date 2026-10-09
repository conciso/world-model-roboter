import numpy as np

from .kinematik import Kinematik
from .regler import Regler


class CrossEntropyMethodPlaner(Regler):
    """Planen im Traum: Cross-Entropy-Method über das World Model, ausgeführt als MPC."""

    def __init__(self, modell, rng, horizont=20, kandidaten=400, runden=4, elite=40):
        self._modell = modell
        self._rng = rng
        self._horizont = horizont
        self._kandidaten = kandidaten
        self._runden = runden
        self._elite = elite
        self._mu = None  # Plan des letzten Schritts, um eins verschoben (Warmstart)

    def zuruecksetzen(self):
        self._mu = None

    def planen(self, zustand, ziel, mu=None):
        if mu is None:
            mu = np.zeros((self._horizont, 2))
        sigma = np.full((self._horizont, 2), 0.7)
        for _ in range(self._runden):
            A = np.clip(mu + sigma * self._rng.normal(size=(self._kandidaten, self._horizont, 2)), -1, 1)
            s = np.repeat(zustand[None], self._kandidaten, axis=0)
            kosten = np.zeros(self._kandidaten)
            for t in range(self._horizont):
                s = self._modell.vorhersage(s, A[:, t])
                kosten += np.linalg.norm(Kinematik.hand_position(s) - ziel, axis=1)
            kosten += 0.02 * (s[:, 2:] ** 2).sum(1)  # am Ende möglichst ruhig stehen
            beste = A[np.argsort(kosten)[:self._elite]]
            mu, sigma = beste.mean(0), beste.std(0) + 0.05

        traum = [zustand]
        for t in range(self._horizont):
            traum.append(self._modell.vorhersage(traum[-1], mu[t]))
        return mu, Kinematik.hand_position(np.array(traum))

    def aktion(self, zustand, ziel):
        plan, traum = self.planen(zustand, ziel, self._mu)
        self._mu = np.vstack([plan[1:], plan[-1:]])
        return plan[0], traum
