import numpy as np

from .kinematik import Kinematik
from .regler import Regler


class CrossEntropyMethodPlaner(Regler):
    """Planen im Traum: Cross-Entropy-Method über das World Model, ausgeführt als MPC."""

    def __init__(self, modell, rng, horizont=20, kandidaten=400, runden=4, elite=40):
        self.modell = modell
        self.rng = rng
        self.horizont = horizont
        self.kandidaten = kandidaten
        self.runden = runden
        self.elite = elite
        self.mu = None  # Plan des letzten Schritts, um eins verschoben (Warmstart)

    def zuruecksetzen(self):
        self.mu = None

    def planen(self, zustand, ziel, mu=None):
        if mu is None:
            mu = np.zeros((self.horizont, 2))
        sigma = np.full((self.horizont, 2), 0.7)
        for _ in range(self.runden):
            A = np.clip(mu + sigma * self.rng.normal(size=(self.kandidaten, self.horizont, 2)), -1, 1)
            s = np.repeat(zustand[None], self.kandidaten, axis=0)
            kosten = np.zeros(self.kandidaten)
            for t in range(self.horizont):
                s = self.modell.vorhersage(s, A[:, t])
                kosten += np.linalg.norm(Kinematik.hand_position(s) - ziel, axis=1)
            kosten += 0.02 * (s[:, 2:] ** 2).sum(1)  # am Ende möglichst ruhig stehen
            beste = A[np.argsort(kosten)[:self.elite]]
            mu, sigma = beste.mean(0), beste.std(0) + 0.05

        traum = [zustand]
        for t in range(self.horizont):
            traum.append(self.modell.vorhersage(traum[-1], mu[t]))
        return mu, Kinematik.hand_position(np.array(traum))

    def aktion(self, zustand, ziel):
        plan, traum = self.planen(zustand, ziel, self.mu)
        self.mu = np.vstack([plan[1:], plan[-1:]])
        return plan[0], traum
