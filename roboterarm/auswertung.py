import numpy as np

from .arm import Arm
from .kinematik import Kinematik
from .mission import Mission


class Auswertung:
    """Zeichnet Traumvergleich und Zielabstände, optional mit Animation im Fenster."""

    def __init__(self, zeige):
        import matplotlib

        self._zeige = zeige
        if not zeige:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        self._plt = plt

    def zeichnen(self, vergleich, abst_wm, abst_naiv, datei):
        plt = self._plt
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
        for (echt, traum), farbe in zip(vergleich, ["#1f77b4", "#2ca02c", "#9467bd"]):
            ax1.plot(echt[:, 0], echt[:, 1], "-", color=farbe, lw=2)
            ax1.plot(traum[:, 0], traum[:, 1], "--", color=farbe, lw=2)
            ax1.plot(*echt[0], "o", color=farbe)
        ax1.add_patch(plt.Circle((0, 0), Kinematik.reichweite(), fill=False, ls=":", color="#999"))
        ax1.plot(0, 0, "ks")
        ax1.plot([], [], "k-", label="echte Simulation (MuJoCo)")
        ax1.plot([], [], "k--", label="Traum des World Models")
        ax1.set_aspect("equal"), ax1.set_xlim(-0.85, 0.85), ax1.set_ylim(-0.85, 0.85)
        ax1.legend(loc="lower left", fontsize=8)
        ax1.set_title("Träumen: Handbahn bei gleichen Motorbefehlen (1,5 s)")

        t = np.arange(len(abst_wm)) * Arm.schrittdauer()
        ax2.plot(t, abst_wm, color="#d62728", lw=2, label="mit World Model")
        ax2.plot(t, abst_naiv, color="#888", lw=1.5, label="naiv, ohne Modell")
        for k in range(1, Mission.anzahl_ziele()):
            ax2.axvline(k * Mission.schritte_pro_ziel() * Arm.schrittdauer(), color="#ccc", ls=":")
        ax2.set_xlabel("Zeit [s]"), ax2.set_ylabel("Abstand Hand zum Ziel [m]")
        ax2.set_title("Planen: vier Ziele nacheinander")
        ax2.legend()
        fig.savefig(datei, dpi=120)
        print(f"Bild gespeichert: {datei}")

    def animieren(self, bilder_wm, bilder_naiv):
        """Öffnet die Fenster (Auswertung und Animation), falls gewünscht."""
        if not self._zeige:
            return
        from matplotlib.animation import FuncAnimation

        plt = self._plt
        fig2, (a1, a2) = plt.subplots(1, 2, figsize=(11, 5.8), layout="constrained")
        b1, b2 = a1.imshow(bilder_wm[0]), a2.imshow(bilder_naiv[0])
        for a in (a1, a2):
            a.axis("off")
        a1.set_title("mit World Model (blau = geträumter Plan)")
        a2.set_title("naiv, ohne Modell")

        def bild(i):
            b1.set_data(bilder_wm[i])
            b2.set_data(bilder_naiv[i])
            return b1, b2

        fig2._anim = FuncAnimation(fig2, bild, frames=len(bilder_wm), interval=50, repeat=True)
        plt.show()
