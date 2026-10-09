import numpy as np

from .arm import Arm
from .kinematik import Kinematik
from .regler import Regler


class NaiverRegler(Regler):
    """Zieht die Hand wie an einer Feder zum Ziel (Jacobi-Transponierte).
    Kennt keine Schwerkraft und kein Modell."""

    def __init__(self, federkonstante=25.0, daempfung=1.0):
        self._federkonstante = federkonstante
        self._daempfung = daempfung

    def aktion(self, zustand, ziel):
        J = Kinematik.jacobi(zustand)
        kraft = self._federkonstante * (ziel - Kinematik.hand_position(zustand))
        drehmoment = J.T @ kraft - self._daempfung * zustand[2:]
        return drehmoment / np.array(Arm.getriebe()), None  # in Motorbefehl umrechnen
