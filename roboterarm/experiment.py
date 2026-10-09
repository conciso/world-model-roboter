import time

import numpy as np

from .arm import Arm
from .auswertung import Auswertung
from .crossentropymethodplaner import CrossEntropyMethodPlaner
from .erkundung import Erkundung
from .mission import Mission
from .naiverregler import NaiverRegler
from .szenenrenderer import SzenenRenderer
from .traumvergleich import TraumVergleich
from .videoschreiber import VideoSchreiber
from .worldmodel import WorldModel


class Experiment:
    """Führt die vier Schritte aus: Erkunden, Lernen, Träumen, Planen. Danach die Darstellung."""

    VIDEO = "roboterarm.mp4"
    BILD = "roboterarm.png"

    def __init__(self, seed=0, zeige=True):
        self.rng = np.random.default_rng(seed)
        self.zeige = zeige
        self.arm = Arm()
        self.modell = None

    def ausfuehren(self):
        daten = self.erkunden()
        self.lernen(*daten)
        vergleich = self.traeumen()
        prot_wm, prot_naiv = self.planen()
        self.darstellen(vergleich, prot_wm, prot_naiv)

    def erkunden(self):
        print("1. Erkunden: zufällige Motorbefehle ...")
        S, A, S2 = Erkundung(self.arm, self.rng).sammeln()
        print(f"   {len(S)} Beobachtungen gesammelt")
        return S, A, S2

    def lernen(self, S, A, S2):
        print("2. Lernen: World Model trainieren ...")
        t0 = time.time()
        self.modell = WorldModel(self.rng)
        self.modell.trainieren(S, A, S2, rng=self.rng)
        print(f"   fertig in {time.time() - t0:.1f} s")

    def traeumen(self):
        print("3. Träumen: Vorstellung vs. Simulation ...")
        return TraumVergleich(self.arm, self.modell, self.rng).ausfuehren()

    def planen(self):
        print("4. Planen: vier Ziele ansteuern ...")
        t0 = time.time()
        mission = Mission(self.arm)
        prot_wm = mission.ausfuehren(CrossEntropyMethodPlaner(self.modell, self.rng))
        prot_naiv = mission.ausfuehren(NaiverRegler())
        print(f"   fertig in {time.time() - t0:.1f} s")
        return prot_wm, prot_naiv

    def darstellen(self, vergleich, prot_wm, prot_naiv):
        abst_wm, abst_naiv = Mission.abstaende(prot_wm), Mission.abstaende(prot_naiv)
        for k in range(len(Mission.ZIELE)):
            ende = (k + 1) * Mission.SCHRITTE_PRO_ZIEL - 1
            print(f"   Ziel {k + 1}: Restabstand mit World Model {abst_wm[ende] * 100:5.1f} cm, "
                  f"naiv {abst_naiv[ende] * 100:5.1f} cm")

        print("Animation rendern ...")
        renderer = SzenenRenderer(self.arm)
        bilder_wm = renderer.bilder(prot_wm, mit_traum=True)
        bilder_naiv = renderer.bilder(prot_naiv, mit_traum=False)
        VideoSchreiber(self.VIDEO).schreiben(bilder_wm, bilder_naiv, abst_wm, abst_naiv)
        print(f"Video gespeichert: {self.VIDEO}")

        auswertung = Auswertung(self.zeige)
        auswertung.zeichnen(vergleich, abst_wm, abst_naiv, self.BILD)
        auswertung.animieren(bilder_wm, bilder_naiv)
