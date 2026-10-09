import numpy as np


class Kinematik:
    """Geometrie des Arms (Armlängen). Mehr kennt der planende Agent nicht."""

    L1, L2 = 0.4, 0.35
    REICHWEITE = L1 + L2

    @staticmethod
    def hand_position(zustand):
        """Vorwärtskinematik in der x-z-Ebene. Positive Winkel drehen nach unten."""
        L1, L2 = Kinematik.L1, Kinematik.L2
        q1, q2 = zustand[..., 0], zustand[..., 1]
        x = L1 * np.cos(q1) + L2 * np.cos(q1 + q2)
        z = -L1 * np.sin(q1) - L2 * np.sin(q1 + q2)
        return np.stack([x, z], axis=-1)

    @staticmethod
    def jacobi(zustand):
        """Ableitung der Handposition nach den beiden Gelenkwinkeln."""
        L1, L2 = Kinematik.L1, Kinematik.L2
        q1, q2 = zustand[0], zustand[1]
        s1, c1, s12, c12 = np.sin(q1), np.cos(q1), np.sin(q1 + q2), np.cos(q1 + q2)
        return np.array([[-L1 * s1 - L2 * s12, -L2 * s12],
                         [-L1 * c1 - L2 * c12, -L2 * c12]])
