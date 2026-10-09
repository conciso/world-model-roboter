import numpy as np

from .kinematik import Kinematik


class Mission:
    """Der Arm steuert nacheinander vier Ziele an, jeweils 3 Sekunden lang."""

    ZIELE = [np.array(z) for z in ([0.45, 0.35], [-0.35, 0.45], [0.55, -0.15], [0.05, 0.62])]
    SCHRITTE_PRO_ZIEL = 60
    START = np.array([np.pi / 2, 0.0, 0.0, 0.0])  # Arm hängt senkrecht nach unten

    def __init__(self, arm):
        self.arm = arm

    def ausfuehren(self, regler):
        """Liefert das Protokoll: pro Schritt (Zustand, Ziel, Traum oder None)."""
        regler.zuruecksetzen()
        self.arm.setzen(self.START)
        protokoll = []
        for ziel in self.ZIELE:
            self.arm.ziel_setzen(ziel)
            for _ in range(self.SCHRITTE_PRO_ZIEL):
                s = self.arm.zustand()
                aktion, traum = regler.aktion(s, ziel)
                protokoll.append((s, ziel, traum))
                self.arm.schritt(aktion)
        return protokoll

    @staticmethod
    def abstaende(protokoll):
        """Abstand der Hand zum jeweiligen Ziel in jedem Schritt."""
        return np.array([np.linalg.norm(Kinematik.hand_position(s) - z) for s, z, _ in protokoll])
