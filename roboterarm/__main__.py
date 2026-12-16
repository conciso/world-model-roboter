import argparse
import time

import numpy as np

from . import auswertung, blockschaltbilder
from .signalfluss import simulieren

VIDEO = "roboterarm.mp4"
BILD = "roboterarm.png"


def bericht(name, verlauf):
    ergebnisse = auswertung.versuche(verlauf)
    for nummer, e in enumerate(ergebnisse):
        beruehrt = "berührt" if e["beruehrt"] else "nicht berührt"
        geliefert = "geliefert" if e["geliefert"] else "nicht geliefert"
        print(f"   {name} Versuch {nummer + 1}: {beruehrt}, {geliefert}; "
              f"Berührung Spitze {e['spitzenkraft']:4.2f} N, Halten {e['haltekraft']:4.2f} N; "
              f"mit Gabel: Zinken bis {e['greifkraft']:4.2f} N, Hand bis {e['handkraft_gabel']:4.2f} N")
    geliefert = sum(e["geliefert"] for e in ergebnisse)
    print(f"   {name}: {geliefert} von {blockschaltbilder.VERSUCHE} Objekten geliefert")


def main():
    parser = argparse.ArgumentParser(prog="roboterarm")
    parser.add_argument("--no-show", action="store_true", help="kein Fenster öffnen, nur Dateien schreiben")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)

    print("Variante A: PID-Regelung ...")
    bsb_a = blockschaltbilder.variante_a()
    v_a = simulieren(bsb_a)
    bericht("A", v_a)

    print("Variante B: MPC mit Weltmodell, Online-Training ...")
    t0 = time.time()
    bsb_b = blockschaltbilder.variante_b(rng)
    v_b = simulieren(bsb_b)
    print(f"   fertig in {time.time() - t0:.1f} s")
    bericht("B", v_b)

    auswertung.video_speichern([v_a, v_b], VIDEO)
    auswertung.bild_speichern([v_a, v_b], BILD)

    if not args.no_show:
        from .gui import zeigen

        zeigen([(bsb_a, v_a), (bsb_b, v_b)])


if __name__ == "__main__":
    main()
