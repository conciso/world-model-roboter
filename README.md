# Hello World: World Model

Ein minimales, lokal lauffähiges World Model in ca. 300 Zeilen Python. Es braucht nur NumPy und Matplotlib, kein PyTorch und keine GPU.

## Die Welt

Ein Gleiter fliegt in einer Box. In der Mitte dreht ein Wirbelsturm, der stärker ist als der Antrieb des Gleiters. An den Wänden prallt der Gleiter ab.

## Ablauf

1. **Erkunden:** Der Agent fliegt zufällig herum und sammelt 18.000 Beobachtungen `(Zustand, Aktion) → nächster Zustand`.
2. **Lernen:** Ein kleines neuronales Netz lernt daraus die Physik. Das ist das World Model. Die echten Formeln oder das Windfeld bekommt es nie zu sehen.
3. **Träumen:** Das Modell sagt Flugbahnen voraus. Der Vergleich mit der echten Welt zeigt, wie gut seine Vorstellung ist.
4. **Planen:** Der Agent soll quer durch den Sturm ein Ziel erreichen. Vor jedem Schritt probiert er 400 Aktionsfolgen nur im Modell aus (Cross-Entropy-Method). Die erste Aktion des besten Plans führt er in der echten Welt aus, dann plant er neu (Model Predictive Control).
   Ein naiver Agent, der einfach Richtung Ziel steuert, wird dagegen vom Sturm weggetragen.

## Einrichtung

Benötigt wird Python 3.14 oder neuer.

Mit [uv](https://docs.astral.sh/uv/) (empfohlen):

```bash
uv sync                        # legt .venv an und installiert die Versionen aus uv.lock
source .venv/bin/activate      # optional, uv run funktioniert auch ohne
```

Ohne uv:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` wird aus `uv.lock` erzeugt und enthält dieselben festen Versionen. Nach einer Änderung der Abhängigkeiten in `pyproject.toml` neu erzeugen:

```bash
uv export --no-hashes --no-dev --no-emit-project --format requirements-txt -o requirements.txt
```

Bei aktivierter venv lassen sich die Skripte auch mit `python` statt `uv run` starten.

## Starten

```bash
uv run world_model.py             # Ausgabe + Bild-Fenster
uv run world_model.py --animate   # zusätzlich Animation: Agent und seine geträumten Pläne
uv run world_model.py --no-show   # nur world_model.png schreiben
```

Laufzeit: ca. 30 Sekunden.

## Zum Experimentieren

- `SCHUB` erhöhen: Der Gleiter wird stärker, und der naive Agent schafft es dann auch.
- In `erkunden()` weniger Episoden: Das Modell lernt schlechter, und die Träume weichen stärker von der Realität ab.
- In `planen()` den `horizont` verkleinern: Der Agent wird kurzsichtig.
- `--seed` ändern.

## Zweites Beispiel: Roboterarm in MuJoCo

Das Paket `roboterarm/` überträgt dasselbe Prinzip auf einen simulierten Roboterarm in der Physik-Engine [MuJoCo](https://mujoco.org).

- **Die Welt:** Der Arm hat zwei Gelenke und bewegt sich in einer senkrechten Ebene gegen die Schwerkraft. Die Motoren sind nur wenig stärker als nötig.
- **Das World Model** lernt aus 30.000 zufälligen Bewegungen die Dynamik des Arms: Trägheit, Schwerkraft und Gelenkreibung. Bekannt ist dem Agenten nur die Geometrie (Armlängen), um die Position der Hand auszurechnen.
- **Die Aufgabe:** Der Arm steuert nacheinander vier Ziele an, jeweils 3 Sekunden lang. Er plant nur im Modell.
- **Der Vergleich:** Ein naiver Regler zieht die Hand wie an einer Feder zum Ziel. Er kennt die Schwerkraft nicht, deshalb hängt der Arm durch.

```bash
uv run start_roboterarm.py              # Animation im Fenster, schreibt roboterarm.mp4 und roboterarm.png
uv run start_roboterarm.py --no-show    # nur Dateien schreiben
```

Der Code ist objektorientiert aufgebaut, jede Klasse steht in einer eigenen Datei:

| Datei | Klasse | Aufgabe |
|---|---|---|
| `kinematik.py` | `Kinematik` | Armlängen, Handposition, Jacobi-Matrix |
| `arm.py` | `Arm` | die echte Welt: MuJoCo-Modell und Simulation |
| `multilayerperceptron.py` | `MultiLayerPerceptron` | kleines neuronales Netz in NumPy |
| `worldmodel.py` | `WorldModel` | lernt (Zustand, Aktion) → nächster Zustand |
| `erkundung.py` | `Erkundung` | sammelt Beobachtungen mit zufälligen Motorbefehlen |
| `traumvergleich.py` | `TraumVergleich` | Traum des Modells gegen echte Simulation |
| `regler.py` | `Regler` | abstrakte Schnittstelle für Steuerungen |
| `crossentropymethodplaner.py` | `CrossEntropyMethodPlaner` | plant im World Model (CEM + MPC) |
| `naiverregler.py` | `NaiverRegler` | Feder-Regler ohne Modell |
| `mission.py` | `Mission` | vier Ziele nacheinander ansteuern |
| `szenenrenderer.py` | `SzenenRenderer` | rendert Einzelbilder mit MuJoCo |
| `videoschreiber.py` | `VideoSchreiber` | schreibt das MP4 |
| `auswertung.py` | `Auswertung` | Diagramme und Animation |
| `experiment.py` | `Experiment` | führt alle Schritte nacheinander aus |

Der Einstiegspunkt mit den Kommandozeilenoptionen steht in `__main__.py`. `start_roboterarm.py` ruft ihn auf; alternativ geht auch `uv run python -m roboterarm`.

Laufzeit: ca. 40 Sekunden. Ergebnis eines Laufs:

| Ziel | mit World Model | naiv |
|---|---|---|
| 1 | 3,6 cm | 34,1 cm |
| 2 | 3,3 cm | 40,0 cm |
| 3 | 2,6 cm | 16,9 cm |
| 4 (fast senkrecht oben) | 14,1 cm | 55,7 cm |

Ziel 4 ist schwer, weil der Arm dort wie ein umgekehrtes Pendel balancieren muss. Kleine Fehler des Modells wirken sich dort stärker aus.

Zum Experimentieren:
- In der XML die Massen (`mass`) ändern: Das World Model lernt die neue Physik von selbst, der naive Regler hängt je nach Gewicht stärker oder schwächer durch.
- In `erkunden()` weniger Episoden: Die Träume werden ungenauer, der Arm verfehlt die Ziele öfter.
- `gear` bei den Motoren verringern: Der Arm muss Schwung holen.
- `horizont` in `planen()` verlängern: Das kann bei Ziel 4 helfen.

## Bezug zu „großen“ World Models

Das Prinzip ist dasselbe wie bei Dreamer, MuZero, Genie oder NVIDIA Cosmos: Das Modell lernt die Dynamik der Umgebung aus Daten und nutzt sie zum Vorhersagen und Planen. Die großen Modelle arbeiten allerdings mit Bildern oder Videos statt mit vier Zahlen. Sie nutzen latente Repräsentationen (z. B. VAE oder Transformer) und lernen auch Belohnungen und Strategien.
