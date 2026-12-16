from functools import partial

import numpy as np

from .regler import ANNAEHERN, FAHRT, TASTEN, kraftregler, mpc_auswahl, mpc_kandidaten, mpc_verfeinern, pid_je_gelenk
from .signalfluss import Block, Blockschaltbild, senke
from .strecke import KONTAKTABSTAND, L2, SCHALE, T_A, ellbogenseite, gelenkwinkel, hand, oberflaechenabstand, roboterarm
from .weltmodell import datenpuffer, weltmodell, weltmodell_init

OBJEKTE = np.array([
    [0.45, 0.35], [-0.35, 0.45], [0.55, -0.15], [0.05, 0.62],
    [0.20, -0.50], [-0.15, -0.45],
])
VERSUCHE = len(OBJEKTE)
TAKTE = VERSUCHE * 400
START = np.array([np.pi / 2, 0.0, 0.0, 0.0])
HORIZONT = 6
RUNDEN = 1

V_MAX = 1.0
A_MAX = np.array([1.0, 4.0])
V_ANNAEHERN = 0.03
HILFSABSTAND = 0.20

F_MIN, F_MAX = 0.2, 1.0
F_G_MIN = 0.3
HALTETAKTE = round(1.5 / T_A)
GREIFTAKTE = round(0.5 / T_A)
GABELSPIEL = 0.03
ZEITLIMIT = round(10 / T_A)
TOLERANZ_GROB = np.array([0.1, 0.5])
TOLERANZ_GENAU = np.array([0.01, 0.05])

HILFSPUNKT, ANNAEHERUNG, KONTAKT, GREIFEN, TRAGEN, FERTIG = range(6)
SCHRITTNAMEN = ("Hilfspunkt", "Annäherung", "Kontakt", "Greifen", "Tragen", "Fertig")


def _anfahrt(objekt):
    unten_links = objekt[0] < 0 and objekt[1] < 0
    seite = -1 if unten_links else 1
    q_kontakt = gelenkwinkel(objekt, seite, L2 + KONTAKTABSTAND)
    p_kontakt = hand(q_kontakt)
    n = (objekt - p_kontakt) / KONTAKTABSTAND
    p_hilf = p_kontakt - n * HILFSABSTAND
    q_hilf = gelenkwinkel(p_hilf, seite)
    return q_hilf, n


ANFAHRTEN = [_anfahrt(objekt) for objekt in OBJEKTE]


def ablaufsteuerung(ablauf, x, x_O, F, F_G):
    versuch, schritt, takte, takte_erfuellt, beruehrt, geliefert = ablauf
    nummer = int(versuch) % len(OBJEKTE)
    objekt = OBJEKTE[nummer]
    q_hilf, n = ANFAHRTEN[nummer]
    q = x[:2]
    dq = x[2:]

    def angekommen(q_ziel, toleranz):
        nah = np.abs(q - q_ziel).max() < toleranz[0]
        ruhig = np.abs(dq).max() < toleranz[1]
        return nah and ruhig

    abstand = oberflaechenabstand(q, objekt)
    im_band = F_MIN <= F <= F_MAX
    gegriffen = F_G.min() >= F_G_MIN
    in_der_gabel = np.linalg.norm(x_O[:2] - hand(q)) < KONTAKTABSTAND + GABELSPIEL
    erfuellt = (schritt == KONTAKT and im_band) or (schritt == GREIFEN and gegriffen)
    takte += 1
    takte_erfuellt = takte_erfuellt + 1 if erfuellt else 0
##TODO emphasize state machine pattern
    if schritt == HILFSPUNKT:
        weiter = angekommen(q_hilf, TOLERANZ_GENAU)
    elif schritt == ANNAEHERUNG:
        weiter = abstand < SCHALE
    elif schritt == KONTAKT:
        weiter = takte_erfuellt >= HALTETAKTE
        beruehrt += weiter
    elif schritt == GREIFEN:
        weiter = takte_erfuellt >= GREIFTAKTE
    elif schritt == TRAGEN:
        weiter = angekommen(START[:2], TOLERANZ_GROB)
        geliefert += weiter and in_der_gabel
    else:
        weiter = False

    if schritt != FERTIG and (weiter or takte > ZEITLIMIT):
        schritt += 1
        takte = 0
        takte_erfuellt = 0
        if schritt > TRAGEN:
            versuch += 1
            schritt = HILFSPUNKT if versuch < VERSUCHE else FERTIG

    q_ziel = START[:2] if schritt in (TRAGEN, FERTIG) else q_hilf
    modus = {ANNAEHERUNG: ANNAEHERN, KONTAKT: TASTEN, GREIFEN: TASTEN}.get(schritt, FAHRT)
    greifer = float(schritt in (GREIFEN, TRAGEN))
    halterung = float(schritt != TRAGEN)
    ablauf_neu = np.array([versuch, schritt, takte, takte_erfuellt, beruehrt, geliefert])
    return q_ziel, np.array(modus), n, objekt, np.array(greifer), np.array(halterung), ablauf_neu


def sollwertfuehrung(q_ziel, modus, n, v_F, q_soll, v_soll):
    if modus != FAHRT:
        v_hand = V_ANNAEHERN if modus == ANNAEHERN else v_F
        p_soll = hand(q_soll) + n * v_hand * T_A
        return gelenkwinkel(p_soll, ellbogenseite(q_soll)), np.zeros(2)
    abstand = q_ziel - q_soll
    richtung = np.sign(abstand)
    v_anfahren = np.abs(v_soll) + A_MAX * T_A
    v_bremsen = np.sqrt(2 * A_MAX * np.abs(abstand))
    v_betrag = np.minimum(np.minimum(v_anfahren, v_bremsen), V_MAX)
    v_neu = richtung * v_betrag
    schritt = np.clip(v_neu * T_A, -np.abs(abstand), np.abs(abstand))
    return q_soll + schritt, v_neu


def summierstelle(soll, ist):
    return soll - ist


def _fuehrung():
    return [
        Block("Ablaufsteuerung", ablaufsteuerung, ("ablauf", "x", "x_O", "F", "F_G"),
              ("q_ziel", "modus", "n", "objekt", "greifer", "halterung", "ablauf+"), (0, 0)),
        Block("Kraftregler", kraftregler, ("F",), ("v_F",), (0, 1)),
        Block("Sollwertführung", sollwertfuehrung, ("q_ziel", "modus", "n", "v_F", "q_soll", "v_soll"),
              ("q_soll+", "v_soll+"), (1, 0)),
    ]


def _roboterarm(ort):
    eingaenge = ("x", "x_G", "x_O", "τ", "greifer", "objekt", "halterung")
    ausgaenge = ("x+", "q+", "x_G+", "x_O+", "F+", "F_spitze+", "F_G+")
    return Block("Roboterarm", roboterarm, eingaenge, ausgaenge, ort)


def _anfangswerte():
    return {
        "x": START,
        "q": START[:2],
        "q_soll": START[:2],
        "v_soll": np.zeros(2),
        "F": np.array(0.0),
        "F_spitze": np.array(0.0),
        "F_G": np.zeros(2),
        "x_G": np.zeros(4),
        "x_O": np.concatenate([OBJEKTE[0], np.zeros(4)]),
        "ablauf": np.zeros(6),
    }


def variante_a():
    bloecke = _fuehrung() + [
        Block("Σ", summierstelle, ("q_soll", "q"), ("e",), (1.8, 0)),
        Block("PID je Gelenk", pid_je_gelenk, ("e", "e_I", "e_alt"), ("τ", "e_I+", "e_alt+"), (2.6, 0)),
        _roboterarm((3.6, 0)),
        senke("Oszilloskop", ("F", "F_G"), (4.6, 1)),
    ]
    anfangswerte = _anfangswerte() | {"e_I": np.zeros(2), "e_alt": np.zeros(2)}
    return Blockschaltbild("Variante A: PID-Regelung", bloecke, anfangswerte, TAKTE)


def variante_b(rng):
    puffer = partial(datenpuffer, rng)
    modell = Block("Weltmodell fθ", weltmodell, ("θ", "x_K", "u_K"), ("x_M",), (2.65, 1))
    optimierer = []
    for runde in range(RUNDEN):
        kandidaten = partial(mpc_kandidaten, rng, 0.5**runde)
        optimierer += [
            Block("MPC-Optimierer", kandidaten, ("x", "U"), ("x_K", "u_K"), (2, 0)),
            modell,
            Block("MPC-Optimierer", mpc_verfeinern, ("u_K", "x_M", "q_soll", "τ"), ("U",), (2, 0)),
        ]
    optimierer[-1] = Block("MPC-Optimierer", mpc_auswahl, ("u_K", "x_M", "q_soll", "τ"),
                           ("τ", "U+", "x_M_opt"), (2, 0))
    bloecke = _fuehrung() + optimierer + [
        _roboterarm((3, 0)),
        Block("Datenpuffer", puffer, ("P", "θ", "τ", "x+"), ("P+", "θ+"), (3.7, 1)),
        senke("Oszilloskop", ("F", "F_G"), (4, -0.8)),
    ]
    anfangswerte = _anfangswerte() | {
        "U": np.zeros((HORIZONT, 2)),
        "τ": np.zeros(2),
        "θ": weltmodell_init(rng),
        "P": ([START], []),
    }
    return Blockschaltbild("Variante B: MPC mit Weltmodell", bloecke, anfangswerte, TAKTE)
