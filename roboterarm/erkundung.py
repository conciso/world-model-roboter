import numpy as np


class Erkundung:
    """Sammelt Beobachtungen (Zustand, Aktion, nächster Zustand) mit zufälligen Motorbefehlen."""

    def __init__(self, arm, rng, episoden=1500, laenge=20):
        self.arm = arm
        self.rng = rng
        self.episoden = episoden
        self.laenge = laenge

    def sammeln(self):
        rng = self.rng
        S, A, S2 = [], [], []
        for _ in range(self.episoden):
            self.arm.setzen(np.concatenate([rng.uniform(-np.pi, np.pi, 2), rng.uniform(-4, 4, 2)]))
            s = self.arm.zustand()
            a = rng.uniform(-1, 1, 2)
            for _ in range(self.laenge):
                a = np.clip(0.7 * a + 0.6 * rng.uniform(-1, 1, 2), -1, 1)
                s2 = self.arm.schritt(a)
                S.append(s), A.append(a), S2.append(s2)
                s = s2
        return np.array(S), np.array(A), np.array(S2)
