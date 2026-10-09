"""
World Model für einen simulierten Roboterarm (MuJoCo)
=====================================================

Ein Arm mit zwei Gelenken (Schulter, Ellbogen) bewegt sich in einer senkrechten
Ebene, also gegen die Schwerkraft. Die Motoren sind nur wenig stärker als nötig,
um den ausgestreckten Arm zu halten.

Ablauf (wie im Hello-World-Beispiel world_model.py):
  1. Erkunden   - zufällige Motorbefehle, MuJoCo simuliert, wir zeichnen auf
  2. Lernen     - ein Multi-Layer Perceptron (NumPy) lernt die Dynamik:
                  (Gelenkwinkel, Geschwindigkeiten, Motorbefehl) -> nächster Zustand
                  Masse, Trägheit, Reibung und Schwerkraft kennt es nicht.
  3. Träumen    - Vorstellung des Modells vs. echte Simulation
  4. Planen     - der Arm steuert nacheinander vier Ziele an. Er plant nur im
                  World Model (CEM + MPC). Bekannt ist ihm nur die Geometrie
                  (Armlängen), um aus Winkeln die Handposition zu berechnen.
                  Vergleich: ein naiver Regler ohne Modell, der die Schwerkraft
                  nicht kennt.

Start:  uv run python -m roboterarm            (Animation im Fenster + MP4 + PNG)
        uv run python -m roboterarm --no-show  (nur Dateien schreiben)
"""

import argparse

from .experiment import Experiment


def main():
    parser = argparse.ArgumentParser(prog="roboterarm", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-show", action="store_true", help="kein Fenster öffnen, nur Dateien schreiben")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    Experiment(seed=args.seed, zeige=not args.no_show).ausfuehren()


if __name__ == "__main__":
    main()
