from collections import namedtuple

import numpy as np

Block = namedtuple("Block", "name funktion eingaenge ausgaenge ort")
Blockschaltbild = namedtuple("Blockschaltbild", "name bloecke anfangswerte takte")

AUFZEICHNUNG_MAX = 100


def senke(name, eingaenge, ort):
    return Block(name, lambda *_: (), eingaenge, (), ort)


def simulieren(bsb):
    signale = dict(bsb.anfangswerte)
    verlauf = {}
    for k in range(bsb.takte):
        signale["k"] = k
        for b in bsb.bloecke:
            eingaenge = [signale[e] for e in b.eingaenge]
            werte = b.funktion(*eingaenge)
            if len(b.ausgaenge) == 1:
                werte = (werte,)
            signale.update(zip(b.ausgaenge, werte))
        for name, wert in signale.items():
            if isinstance(wert, np.ndarray) and wert.size <= AUFZEICHNUNG_MAX:
                verlauf.setdefault(name, []).append(wert)
        naechste = [name for name in signale if name.endswith("+")]
        for name in naechste:
            signale[name.removesuffix("+")] = signale[name]
    return {name: np.array(werte) for name, werte in verlauf.items()}
