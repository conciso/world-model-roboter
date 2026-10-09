# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "matplotlib"]
# ///
"""
Hello World für World Models
============================

Eine kleine 2D-Welt: Ein Gleiter fliegt in einer Box. In der Mitte dreht ein
Wirbelsturm, an den Wänden prallt der Gleiter ab, Luftreibung bremst ihn.

Ablauf:
  1. Erkunden   - Der Agent fliegt zufällig herum und sammelt Beobachtungen
                  (Zustand, Aktion, nächster Zustand).
  2. Lernen     - Ein kleines neuronales Netz (reines NumPy) lernt daraus die
                  Physik der Welt: (Zustand, Aktion) -> nächster Zustand.
                  Das ist das World Model. Die echten Formeln sieht es nie.
  3. Träumen    - Wir lassen das Modell Flugbahnen "vorstellen" und vergleichen
                  sie mit der echten Welt.
  4. Planen     - Der Agent soll ein Ziel erreichen. Er probiert hunderte
                  Aktionsfolgen ausschließlich im World Model aus (CEM-Planer),
                  führt dann nur die erste Aktion in der echten Welt aus und
                  plant neu (Model Predictive Control).

Start:  uv run world_model.py            (Bild + Fenster)
        uv run world_model.py --animate  (zusätzlich Animation des Planens)
        uv run world_model.py --no-show  (nur PNG speichern)
"""

import argparse
import time

import numpy as np

# ---------------------------------------------------------------------------
# 1. Die echte Welt (dem World Model unbekannt)
# ---------------------------------------------------------------------------

DT = 0.1
MITTE = np.array([0.5, 0.5])
SCHUB = 0.5  # der Gleiter ist schwächer als der Sturm im Zentrum


def wind(pos):
    """Wirbel um die Mitte, der nach außen schnell abklingt."""
    d = pos - MITTE
    staerke = 9.0 * np.exp(-(d**2).sum(-1, keepdims=True) / 0.05)
    return staerke * np.stack([-d[..., 1], d[..., 0]], axis=-1)


def welt_schritt(zustand, aktion):
    """Echte Physik. zustand = (x, y, vx, vy), aktion = (ax, ay) in [-1, 1].
    Funktioniert für einzelne Zustände und für ganze Batches."""
    p, v = zustand[..., :2], zustand[..., 2:]
    a = np.clip(aktion, -1.0, 1.0)
    v = v + DT * (SCHUB * a + wind(p) - 0.8 * v)
    p = p + DT * v
    # Abprallen an den Wänden
    unten, oben = p < 0.0, p > 1.0
    p = np.where(unten, -p, np.where(oben, 2.0 - p, p))
    v = np.where(unten | oben, -0.8 * v, v)
    return np.concatenate([p, v], axis=-1)


# ---------------------------------------------------------------------------
# 2. Das World Model: ein kleines MLP in reinem NumPy
# ---------------------------------------------------------------------------


class MLP:
    def __init__(self, groessen, rng):
        self.W = [rng.normal(0, np.sqrt(1 / i), (i, o)) for i, o in zip(groessen[:-1], groessen[1:])]
        self.b = [np.zeros(o) for o in groessen[1:]]

    def forward(self, x):
        aktivierungen = [x]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if i < len(self.W) - 1:
                x = np.tanh(x)
            aktivierungen.append(x)
        return x, aktivierungen

    def backward(self, aktivierungen, grad):
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        for i in reversed(range(len(self.W))):
            gW[i] = aktivierungen[i].T @ grad
            gb[i] = grad.sum(0)
            if i > 0:
                grad = (grad @ self.W[i].T) * (1 - aktivierungen[i] ** 2)
        return gW + gb

    def parameter(self):
        return self.W + self.b


class WorldModel:
    """Lernt: (Zustand, Aktion) -> Änderung des Zustands."""

    def __init__(self, rng):
        self.netz = MLP([6, 128, 128, 4], rng)

    def trainieren(self, zustaende, aktionen, naechste, epochen=200, batch=256, lr=2e-3, rng=None):
        X = np.concatenate([zustaende, aktionen], axis=1)
        Y = naechste - zustaende
        self.x_mu, self.x_sd = X.mean(0), X.std(0) + 1e-8
        self.y_mu, self.y_sd = Y.mean(0), Y.std(0) + 1e-8
        Xn, Yn = (X - self.x_mu) / self.x_sd, (Y - self.y_mu) / self.y_sd

        params = self.netz.parameter()
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        schritt = 0
        for epoche in range(epochen):
            perm = rng.permutation(len(Xn))
            for start in range(0, len(Xn), batch):
                idx = perm[start : start + batch]
                vorhersage, akt = self.netz.forward(Xn[idx])
                fehler = vorhersage - Yn[idx]
                grads = self.netz.backward(akt, 2 * fehler / len(idx))
                # Adam
                schritt += 1
                for p, g, mi, vi in zip(params, grads, m, v):
                    mi *= 0.9
                    mi += 0.1 * g
                    vi *= 0.999
                    vi += 0.001 * g * g
                    m_hat = mi / (1 - 0.9**schritt)
                    v_hat = vi / (1 - 0.999**schritt)
                    p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
            if epoche % 40 == 0 or epoche == epochen - 1:
                mse = ((self.netz.forward(Xn)[0] - Yn) ** 2).mean()
                print(f"   Epoche {epoche:3d}  Fehler (normiert): {mse:.4f}")

    def vorhersage(self, zustand, aktion):
        """Ein Schritt im 'Traum'. Funktioniert für Batches."""
        x = (np.concatenate([zustand, np.clip(aktion, -1, 1)], axis=-1) - self.x_mu) / self.x_sd
        delta = self.netz.forward(x)[0] * self.y_sd + self.y_mu
        return zustand + delta


# ---------------------------------------------------------------------------
# 3. Daten sammeln durch zufälliges Erkunden
# ---------------------------------------------------------------------------


def erkunden(rng, episoden=1500, laenge=12):
    S, A, S2 = [], [], []
    for _ in range(episoden):
        s = np.concatenate([rng.uniform(0, 1, 2), rng.uniform(-1, 1, 2)])
        a = rng.uniform(-1, 1, 2)
        for _ in range(laenge):
            a = np.clip(0.7 * a + 0.6 * rng.uniform(-1, 1, 2), -1, 1)  # etwas Trägheit
            s2 = welt_schritt(s, a)
            S.append(s), A.append(a), S2.append(s2)
            s = s2
    return np.array(S), np.array(A), np.array(S2)


# ---------------------------------------------------------------------------
# 4. Planen im Traum (Cross-Entropy-Method + Model Predictive Control)
# ---------------------------------------------------------------------------


def planen(modell, zustand, ziel, rng, mu=None, horizont=25, kandidaten=400, runden=4, elite=40):
    if mu is None:
        mu = np.zeros((horizont, 2))
    sigma = np.full((horizont, 2), 0.8)
    for _ in range(runden):
        A = np.clip(mu + sigma * rng.normal(size=(kandidaten, horizont, 2)), -1, 1)
        s = np.repeat(zustand[None], kandidaten, axis=0)
        kosten = np.zeros(kandidaten)
        for t in range(horizont):
            s = modell.vorhersage(s, A[:, t])
            kosten += np.linalg.norm(s[:, :2] - ziel, axis=1)
        beste = A[np.argsort(kosten)[:elite]]
        mu, sigma = beste.mean(0), beste.std(0) + 0.05

    # Den besten Plan einmal "träumen", nur für die Darstellung
    traum = [zustand]
    for t in range(horizont):
        traum.append(modell.vorhersage(traum[-1], mu[t]))
    return mu, np.array(traum)


def mission(modell, start, ziel, rng, schritte=90):
    s = start.copy()
    bahn, traeume = [s], []
    mu = None
    for _ in range(schritte):
        plan, traum = planen(modell, s, ziel, rng, mu)
        traeume.append(traum)
        s = welt_schritt(s, plan[0])  # nur die erste Aktion wird echt ausgeführt
        bahn.append(s)
        mu = np.vstack([plan[1:], plan[-1:]])  # Plan für den nächsten Schritt weiterverwenden
    return np.array(bahn), traeume


def naiver_flug(start, ziel, schritte=90):
    """Vergleich ohne World Model: einfach Richtung Ziel steuern."""
    s = start.copy()
    bahn = [s]
    for _ in range(schritte):
        s = welt_schritt(s, 3.0 * (ziel - s[:2]) - 1.5 * s[2:])
        bahn.append(s)
    return np.array(bahn)


# ---------------------------------------------------------------------------
# Darstellung
# ---------------------------------------------------------------------------


def windfeld(ax):
    g = np.linspace(0, 1, 17)
    X, Y = np.meshgrid(g, g)
    W = wind(np.stack([X, Y], -1))
    ax.quiver(X, Y, W[..., 0], W[..., 1], color="#9bb", alpha=0.6, width=0.003)
    ax.set_xlim(0, 1), ax.set_ylim(0, 1), ax.set_aspect("equal")
    ax.set_xticks([]), ax.set_yticks([])


def zeichnen(daten, vergleiche, bahn, traeume, naiv, start, ziel, zeige, animieren):
    import matplotlib

    if not zeige:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16, 6.2), layout="constrained")

    ax = axes[0]
    windfeld(ax)
    ax.scatter(daten[:, 0], daten[:, 1], s=1, alpha=0.15, color="#c66")
    ax.set_title("Erkunden: gesammelte Beobachtungen\n(Pfeile = Wirbelsturm, dem Modell unbekannt)")

    ax = axes[1]
    windfeld(ax)
    farben = ["#1f77b4", "#2ca02c", "#9467bd"]
    for (echt, traum), f in zip(vergleiche, farben):
        ax.plot(echt[:, 0], echt[:, 1], "-", color=f, lw=2)
        ax.plot(traum[:, 0], traum[:, 1], "--", color=f, lw=2)
        ax.plot(*echt[0, :2], "o", color=f)
    ax.plot([], [], "k-", label="echte Welt")
    ax.plot([], [], "k--", label="Traum des World Models")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Träumen: gleiche Aktionen,\nechte Welt vs. Vorstellung (25 Schritte)")

    ax = axes[2]
    windfeld(ax)
    for traum in traeume[::6]:
        ax.plot(traum[:, 0], traum[:, 1], ":", color="#f90", lw=1)
    ax.plot(naiv[:, 0], naiv[:, 1], "-", color="#888", lw=1.5, label="naiv, ohne World Model")
    ax.plot(bahn[:, 0], bahn[:, 1], "-", color="#d62728", lw=2.5, label="mit World Model")
    ax.plot([], [], ":", color="#f90", label="geträumte Pläne")
    ax.plot(*start[:2], "o", color="k", ms=8, label="Start")
    ax.plot(*ziel, "*", color="gold", mec="k", ms=18, label="Ziel")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Planen im Traum, Handeln in der Welt")

    fig.savefig("world_model.png", dpi=120)
    print("\nBild gespeichert: world_model.png")

    if animieren and zeige:
        from matplotlib.animation import FuncAnimation

        fig2, ax2 = plt.subplots(figsize=(6.5, 6.5))
        windfeld(ax2)
        ax2.plot(*ziel, "*", color="gold", mec="k", ms=20)
        (flug,) = ax2.plot([], [], "-", color="#d62728", lw=2.5)
        (gleiter,) = ax2.plot([], [], "o", color="#d62728", ms=10)
        (plan,) = ax2.plot([], [], "o:", color="#f90", ms=3)
        titel = ax2.set_title("")

        def bild(i):
            flug.set_data(bahn[: i + 1, 0], bahn[: i + 1, 1])
            gleiter.set_data([bahn[i, 0]], [bahn[i, 1]])
            if i < len(traeume):
                plan.set_data(traeume[i][:, 0], traeume[i][:, 1])
            titel.set_text(f"Schritt {i}: orange = was der Agent sich vorstellt")
            return flug, gleiter, plan, titel

        fig2._anim = FuncAnimation(fig2, bild, frames=len(bahn), interval=120, repeat=True)

    if zeige:
        plt.show()


# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--animate", action="store_true", help="Planen als Animation zeigen")
    parser.add_argument("--no-show", action="store_true", help="kein Fenster öffnen, nur PNG speichern")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)

    print("Erkunden: zufällig herumfliegen ...")
    S, A, S2 = erkunden(rng)
    print(f"   {len(S)} Beobachtungen gesammelt")

    print("2. Lernen: World Model trainieren ...")
    t0 = time.time()
    modell = WorldModel(rng)
    modell.trainieren(S, A, S2, rng=rng)
    print(f"   fertig in {time.time() - t0:.1f} s")

    print("Träumen: Vorstellung vs. Realität ...")
    vergleiche = []
    for start in ([0.15, 0.5, 0.3, 0.0], [0.5, 0.15, 0.0, 0.2], [0.8, 0.8, -0.2, -0.2]):
        echt = traum = np.array(start)
        echt_bahn, traum_bahn = [echt], [traum]
        aktionen = np.clip(rng.normal(0, 0.5, (25, 2)) + rng.uniform(-0.5, 0.5, 2), -1, 1)
        for a in aktionen:
            echt = welt_schritt(echt, a)
            traum = modell.vorhersage(traum, a)  # das Modell füttert sich selbst
            echt_bahn.append(echt), traum_bahn.append(traum)
        echt_bahn, traum_bahn = np.array(echt_bahn), np.array(traum_bahn)
        abw = np.linalg.norm(echt_bahn[:, :2] - traum_bahn[:, :2], axis=1)
        print(f"   Abweichung nach 10 Schritten: {abw[10]:.3f}, nach 25: {abw[25]:.3f} (Boxbreite = 1)")
        vergleiche.append((echt_bahn, traum_bahn))

    print("4. Planen: Ziel erreichen, nur mit dem World Model ...")
    start, ziel = np.array([0.15, 0.5, 0.0, 0.0]), np.array([0.85, 0.5])
    bahn, traeume = mission(modell, start, ziel, rng)
    abstand = np.linalg.norm(bahn[:, :2] - ziel, axis=1)
    erreicht = np.argmax(abstand < 0.05) if (abstand < 0.05).any() else None
    print(f"   Ziel {'erreicht nach ' + str(erreicht) + ' Schritten' if erreicht else 'nicht erreicht'}, "
          f"Endabstand {abstand[-1]:.3f}")
    naiv = naiver_flug(start, ziel)
    abstand_naiv = np.linalg.norm(naiv[:, :2] - ziel, axis=1)
    print(f"   Zum Vergleich, naiver Agent ohne World Model: Endabstand {abstand_naiv[-1]:.3f}")

    zeichnen(S, vergleiche, bahn, traeume, naiv, start, ziel, not args.no_show, args.animate)


if __name__ == "__main__":
    main()
