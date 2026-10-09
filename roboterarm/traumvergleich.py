import numpy as np

from .kinematik import Kinematik


class TraumVergleich:
    """Gleiche Motorbefehle einmal in der echten Simulation, einmal nur im World Model."""

    STARTS = ([np.pi / 2, 0, 0, 0], [0.3, 1.2, 0, 0], [-0.8, -0.5, 1.0, 0])

    def __init__(self, arm, modell, rng, schritte=30):
        self.arm = arm
        self.modell = modell
        self.rng = rng
        self.schritte = schritte

    def ausfuehren(self):
        """Liefert pro Startzustand die Handbahnen (echt, geträumt)."""
        vergleich = []
        for start in self.STARTS:
            echt = traum = np.array(start, dtype=float)
            self.arm.setzen(echt)
            echt_bahn, traum_bahn = [echt], [traum]
            aktionen = np.clip(self.rng.normal(0, 0.6, (self.schritte, 2)) + self.rng.uniform(-0.5, 0.5, 2), -1, 1)
            for a in aktionen:
                echt = self.arm.schritt(a)
                traum = self.modell.vorhersage(traum, a)
                echt_bahn.append(echt), traum_bahn.append(traum)
            e = Kinematik.hand_position(np.array(echt_bahn))
            t = Kinematik.hand_position(np.array(traum_bahn))
            abw = np.linalg.norm(e - t, axis=1)
            print(f"   Abweichung der Hand nach 10 Schritten: {abw[10] * 100:.1f} cm, "
                  f"nach {self.schritte}: {abw[self.schritte] * 100:.1f} cm")
            vergleich.append((e, t))
        return vergleich
