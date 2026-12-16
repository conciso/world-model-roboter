from itertools import count

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Rectangle
from matplotlib.widgets import Button, Slider

from .auswertung import kamerabild

B, B_SUMME, H, DX, DY = 1.9, 0.6, 1.0, 4.6, 3.2
RAND, VERSATZ, BAHN = 0.4, 0.16, 0.2


def _mitte(ort):
    return np.array([ort[0] * DX, -ort[1] * DY])


def _breite(name):
    return B_SUMME if name.startswith("Σ") else B


def _port(box, i, n, seite):
    x, y = _mitte(box["ort"])
    port_x = x + seite * box["breite"] / 2
    port_y = y + H / 2 - H * (i + 0.5) / n
    return np.array([port_x, port_y])


def _wert(verlauf, s, k):
    if s not in verlauf:
        return s
    v = verlauf[s][k]
    if v.size > 4:
        return f"{s} = " + "×".join(map(str, v.shape))
    return f"{s} = " + np.array2string(v, precision=1, suppress_small=True)


def _boxen(bsb):
    boxen = {}
    for b in bsb.bloecke:
        box = boxen.setdefault(b.name, {"ort": b.ort, "breite": _breite(b.name), "ein": [], "aus": []})
        box["ein"] += [s for s in b.eingaenge if s not in box["ein"]]
        box["aus"] += [s for s in b.ausgaenge if s not in box["aus"]]

    quelle = {}
    for name, box in boxen.items():
        for s in box["aus"]:
            quelle[s] = name
            quelle.setdefault(s.removesuffix("+"), name)

    for name, box in boxen.items():
        box["ein"] = [s for s in box["ein"] if quelle.get(s, name) != name]
    fremd = {s for box in boxen.values() for s in box["ein"]}
    for box in boxen.values():
        box["aus"] = [s for s in box["aus"] if s in fremd or s.removesuffix("+") in fremd]
    return boxen, quelle


def _frei(punkte, boxen, q, b):
    for p, r in zip(punkte, punkte[1:]):
        for name, box in boxen.items():
            if name in (q, b):
                continue
            x, y = _mitte(box["ort"])
            halb = box["breite"] / 2
            kreuzt_x = min(p[0], r[0]) < x + halb and max(p[0], r[0]) > x - halb
            kreuzt_y = min(p[1], r[1]) < y + H / 2 and max(p[1], r[1]) > y - H / 2
            if kreuzt_x and kreuzt_y:
                return False
    return True


def _leitung(S, E, q, b, i, boxen, bahnen):
    if E[0] > S[0]:
        for m in (E[0] - RAND - VERSATZ * i, S[0] + RAND + VERSATZ * i):
            punkte = [S, (m, S[1]), (m, E[1]), E]
            if _frei(punkte, boxen, q, b):
                return punkte
    n = next(bahnen)
    yq = _mitte(boxen[q]["ort"])[1]
    yb = _mitte(boxen[b]["ort"])[1]
    oben = yq > yb or (yq == yb and E[0] > S[0])
    a = S[0] + RAND / 2 + VERSATZ * n / 2
    z = E[0] - RAND - VERSATZ * i
    for seite in (oben, not oben):
        if seite:
            lage = max(yq, yb) + H / 2 + BAHN * n
        else:
            lage = min(yq, yb) - H / 2 - BAHN * n
        punkte = [S, (a, S[1]), (a, lage), (z, lage), (z, E[1]), E]
        if _frei(punkte, boxen, q, b):
            return punkte
    return punkte


def blockschaltbild_zeichnen(ax, bsb):
    ax.clear()
    ax.set_axis_off()
    ax.set_aspect("equal")
    boxen, quelle = _boxen(bsb)
    beschriftung = {}
    texte = []
    for name, box in boxen.items():
        x, y = _mitte(box["ort"])
        farbe = "#dde8f3" if box["aus"] else "#f3f3f3"
        breite = box["breite"]
        ecke = (x - breite / 2, y - H / 2)
        ax.add_patch(Rectangle(ecke, breite, H, fc=farbe, ec="k", lw=1.2))
        texte.append((ax.text(x, y, name, ha="center", va="center"), 10))
        for j, s in enumerate(box["aus"]):
            p = _port(box, j, len(box["aus"]), 1)
            text = ax.text(p[0] + 0.06, p[1] + 0.03, s, va="bottom", color="#04a")
            beschriftung[s] = text
            texte.append((text, 8))

    pfeil = dict(arrowstyle="-|>", color="k", lw=0.9, shrinkA=0, shrinkB=0)
    bahnen = count(1)
    for name, box in boxen.items():
        for i, s in enumerate(box["ein"]):
            if s not in quelle:
                continue
            q = quelle[s]
            aus = boxen[q]["aus"]
            j = aus.index(s) if s in aus else aus.index(s + "+")
            S = _port(boxen[q], j, len(aus), 1)
            E = _port(box, i, len(box["ein"]), -1)
            punkte = _leitung(S, E, q, name, i, boxen, bahnen)
            xs, ys = zip(*punkte)
            ax.plot(xs[:-1], ys[:-1], "k-", lw=0.9)
            ax.annotate("", E, punkte[-2], arrowprops=pfeil)
    ax.autoscale_view()
    ax.margins(0.03)
    links, rechts = ax.get_xlim()
    ax.set_xlim(links, rechts + 1.2)
    massstab = min(1.0, 34 / (rechts - links))
    for text, groesse in texte:
        text.set_fontsize(groesse * massstab)
    ax.text(0.0, 0.0, "s+ : Signal s im nächsten Takt (z⁻¹)", transform=ax.transAxes, fontsize=8, color="#666")
    return beschriftung


def zeigen(paare):
    fig = plt.figure(figsize=(18, 10.5))
    fig.canvas.manager.set_window_title("Blockschaltbild Roboterarm")
    ax_bsb = fig.add_axes((0.01, 0.37, 0.98, 0.58))
    ax_kamera = fig.add_axes((0.01, 0.05, 0.26, 0.31))
    ax_kamera.set_axis_off()
    ax_scope = fig.add_axes((0.32, 0.11, 0.66, 0.24))
    auswahl = []
    for nummer, (bsb, _) in enumerate(paare):
        knopf = Button(fig.add_axes((0.01 + 0.2 * nummer, 0.965, 0.19, 0.028)), bsb.name)
        knopf.label.set_fontsize(9)
        auswahl.append(knopf)
    takt = Slider(fig.add_axes((0.36, 0.02, 0.5, 0.025)), "Takt k", 0, 1, valinit=0, valstep=1)
    start = Button(fig.add_axes((0.91, 0.012, 0.08, 0.04)), "Start/Stopp")
    aktiv = {"lauf": True}

    def umschalten(nummer):
        bsb, verlauf = paare[nummer]
        for i, knopf in enumerate(auswahl):
            knopf.color = "#9ec5ee" if i == nummer else "0.85"
            knopf.ax.set_facecolor(knopf.color)
        texte = blockschaltbild_zeichnen(ax_bsb, bsb)
        aktiv.update(bsb=bsb, verlauf=verlauf, texte=texte)
        ax_scope.clear()
        oszilloskop = next(b for b in bsb.bloecke if b.name == "Oszilloskop")
        for n, s in enumerate(oszilloskop.eingaenge):
            linie = "--" if n == 0 else "-"
            for i, kurve in enumerate(np.atleast_2d(verlauf[s].T)):
                ax_scope.plot(kurve, linie, color=f"C{i}", lw=1.2, label=f"{s}{i + 1}")
        aktiv["cursor"] = ax_scope.axvline(0, color="k", lw=0.8)
        ax_scope.set_title("Oszilloskop", fontsize=10)
        ax_scope.set_xlabel("Takt k")
        ax_scope.set_ylabel(", ".join(oszilloskop.eingaenge))
        ax_scope.legend(loc="upper right", fontsize=8)
        takt.valmax = bsb.takte - 1
        takt.ax.set_xlim(0, bsb.takte - 1)
        takt.set_val(0)

    def aktualisieren(k):
        k = int(k)
        bsb = aktiv["bsb"]
        verlauf = aktiv["verlauf"]
        for s, text in aktiv["texte"].items():
            text.set_text(_wert(verlauf, s, k))
        bild = kamerabild(verlauf, k)
        if "bild" in aktiv:
            aktiv["bild"].set_data(bild)
        else:
            aktiv["bild"] = ax_kamera.imshow(bild)
        aktiv["cursor"].set_xdata([k, k])
        breite = min(bsb.takte, 240)
        links = max(k - breite // 2, 0)
        links = min(links, bsb.takte - breite)
        ax_scope.set_xlim(links, links + breite)
        fig.canvas.draw_idle()

    def weiter(_):
        if aktiv["lauf"]:
            naechster = (takt.val + 1) % aktiv["bsb"].takte
            takt.set_val(naechster)

    def start_stopp(_):
        aktiv["lauf"] = not aktiv["lauf"]

    takt.on_changed(aktualisieren)
    for nummer, knopf in enumerate(auswahl):
        knopf.on_clicked(lambda _, nummer=nummer: umschalten(nummer))
    start.on_clicked(start_stopp)
    umschalten(0)
    animation = FuncAnimation(fig, weiter, interval=50, cache_frame_data=False)
    plt.show()
    return animation
