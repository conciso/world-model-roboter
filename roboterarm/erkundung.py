import numpy as np


class Erkundung:
    """Sammelt Beobachtungen (Zustand, Aktion, nächster Zustand) mit zufälligen Motorbefehlen."""

    def __init__(self, arm, rng, episoden=1500, laenge=20):
        self._arm = arm
        self._rng = rng
        self._episoden = episoden
        self._laenge = laenge

    def sammeln(self):
        rng = self._rng
        S, A, S2 = [], [], []
        for _ in range(self._episoden):
            self._arm.setzen(np.concatenate([rng.uniform(-np.pi, np.pi, 2), rng.uniform(-4, 4, 2)]))
            s = self._arm.zustand()
            a = rng.uniform(-1, 1, 2)
            for _ in range(self._laenge):
                a = np.clip(0.7 * a + 0.6 * rng.uniform(-1, 1, 2), -1, 1)
                s2 = self._arm.schritt(a)
                S.append(s), A.append(a), S2.append(s2)
                s = s2
        return np.array(S), np.array(A), np.array(S2)
