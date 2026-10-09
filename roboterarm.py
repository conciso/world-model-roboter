# /// script
# requires-python = ">=3.10"
# dependencies = ["mujoco", "numpy", "matplotlib", "imageio-ffmpeg"]
# ///
"""
World Model für einen simulierten Roboterarm (MuJoCo)
=====================================================

Ein Arm mit zwei Gelenken (Schulter, Ellbogen) bewegt sich in einer senkrechten
Ebene, also gegen die Schwerkraft. Die Motoren sind nur wenig stärker als nötig,
um den ausgestreckten Arm zu halten.

Ablauf (wie im Hello-World-Beispiel world_model.py):
  1. Erkunden   - zufällige Motorbefehle, MuJoCo simuliert, wir zeichnen auf
  2. Lernen     - ein NumPy-MLP lernt die Dynamik des Arms:
                  (Gelenkwinkel, Geschwindigkeiten, Motorbefehl) -> nächster Zustand
                  Masse, Trägheit, Reibung und Schwerkraft kennt es nicht.
  3. Träumen    - Vorstellung des Modells vs. echte Simulation
  4. Planen     - der Arm steuert nacheinander vier Ziele an. Er plant nur im
                  World Model (CEM + MPC). Bekannt ist ihm nur die Geometrie
                  (Armlängen), um aus Winkeln die Handposition zu berechnen.
                  Vergleich: ein naiver Regler ohne Modell, der die Schwerkraft
                  nicht kennt.

Start:  uv run roboterarm.py            (Animation im Fenster + MP4 + PNG)
        uv run roboterarm.py --no-show  (nur Dateien schreiben)
"""

import argparse
import time

import mujoco
import numpy as np

# ---------------------------------------------------------------------------
# 1. Die echte Welt: MuJoCo-Modell des Arms
# ---------------------------------------------------------------------------

L1, L2 = 0.4, 0.35
SUBSTEPS = 5  # 5 x 10 ms = 50 ms pro Steuerschritt

ARM_XML = f"""
<mujoco model="roboterarm">
  <option timestep="0.01" gravity="0 0 -9.81"/>
  <visual><global offwidth="480" offheight="480"/><headlight ambient=".35 .35 .35"/></visual>
  <default><geom contype="0" conaffinity="0"/></default>
  <asset>
    <texture name="raster" type="2d" builtin="checker" rgb1=".85 .88 .9" rgb2=".78 .82 .85" width="256" height="256"/>
    <material name="raster" texture="raster" texrepeat="6 6"/>
    <texture type="skybox" builtin="gradient" rgb1=".95 .97 1" rgb2=".75 .8 .85" width="32" height="512"/>
  </asset>
  <worldbody>
    <light pos="0 -1.5 2" dir="0 0.6 -1" diffuse=".7 .7 .7" specular=".2 .2 .2"/>
    <geom type="plane" size="2 2 .1" pos="0 0 -0.85" material="raster"/>
    <geom type="box" size="2 .01 2" pos="0 0.12 0" material="raster"/>
    <camera name="seite" pos="0 -2.3 0" xyaxes="1 0 0 0 0 1"/>
    <geom type="cylinder" size=".06 .04" pos="0 0.04 0" euler="90 0 0" rgba=".25 .28 .3 1"/>
    <body name="oberarm">
      <joint name="schulter" type="hinge" axis="0 1 0" damping="0.3" armature="0.01"/>
      <geom type="capsule" fromto="0 0 0 {L1} 0 0" size="0.035" mass="1.0" rgba=".35 .4 .45 1"/>
      <body name="unterarm" pos="{L1} 0 0">
        <joint name="ellbogen" type="hinge" axis="0 1 0" damping="0.15" armature="0.005"/>
        <geom type="capsule" fromto="0 0 0 {L2} 0 0" size="0.028" mass="0.6" rgba=".55 .6 .65 1"/>
        <site name="hand" pos="{L2} 0 0" size="0.035" rgba=".15 .6 .3 1"/>
      </body>
    </body>
    <body name="ziel" mocap="true" pos="0.3 0 0.3">
      <geom type="sphere" size="0.045" rgba="1 0 0 .8"/>
    </body>
  </worldbody>
  <actuator>
    <motor joint="schulter" gear="7" ctrlrange="-1 1" ctrllimited="true"/>
    <motor joint="ellbogen" gear="2.5" ctrlrange="-1 1" ctrllimited="true"/>
  </actuator>
</mujoco>
"""


class Arm:
    """Dünne Hülle um MuJoCo. zustand = (q1, q2, dq1, dq2)."""

    def __init__(self):
        self.model = mujoco.MjModel.from_xml_string(ARM_XML)
        self.data = mujoco.MjData(self.model)

    def setzen(self, zustand):
        self.data.qpos[:] = zustand[:2]
        self.data.qvel[:] = zustand[2:]
        mujoco.mj_forward(self.model, self.data)

    def zustand(self):
        return np.concatenate([self.data.qpos, self.data.qvel]).copy()

    def schritt(self, aktion):
        self.data.ctrl[:] = np.clip(aktion, -1, 1)
        for _ in range(SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
        return self.zustand()

    def ziel_setzen(self, ziel):
        self.data.mocap_pos[0] = [ziel[0], 0.0, ziel[1]]

    def hand(self):
        return self.data.site_xpos[0][[0, 2]].copy()


def hand_position(zustand):
    """Vorwärtskinematik in der x-z-Ebene. Positive Winkel drehen nach unten."""
    q1, q2 = zustand[..., 0], zustand[..., 1]
    x = L1 * np.cos(q1) + L2 * np.cos(q1 + q2)
    z = -L1 * np.sin(q1) - L2 * np.sin(q1 + q2)
    return np.stack([x, z], axis=-1)


# ---------------------------------------------------------------------------
# 2. Das World Model (gleiches NumPy-MLP wie in world_model.py)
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


def merkmale(zustand, aktion):
    """Winkel als sin/cos, damit 0 und 2*pi für das Netz gleich aussehen."""
    q, dq = zustand[..., :2], zustand[..., 2:]
    return np.concatenate([np.sin(q), np.cos(q), dq, np.clip(aktion, -1, 1)], axis=-1)


class WorldModel:
    """Lernt: (Zustand, Aktion) -> Änderung des Zustands in 50 ms."""

    def __init__(self, rng):
        self.netz = MLP([8, 128, 128, 4], rng)

    def trainieren(self, zustaende, aktionen, naechste, epochen=120, batch=256, lr=2e-3, rng=None):
        X = merkmale(zustaende, aktionen)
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
                grads = self.netz.backward(akt, 2 * (vorhersage - Yn[idx]) / len(idx))
                schritt += 1
                for p, g, mi, vi in zip(params, grads, m, v):
                    mi *= 0.9
                    mi += 0.1 * g
                    vi *= 0.999
                    vi += 0.001 * g * g
                    p -= lr * (mi / (1 - 0.9**schritt)) / (np.sqrt(vi / (1 - 0.999**schritt)) + 1e-8)
            if epoche % 30 == 0 or epoche == epochen - 1:
                mse = ((self.netz.forward(Xn)[0] - Yn) ** 2).mean()
                print(f"   Epoche {epoche:3d}  Fehler (normiert): {mse:.4f}")

    def vorhersage(self, zustand, aktion):
        x = (merkmale(zustand, aktion) - self.x_mu) / self.x_sd
        return zustand + self.netz.forward(x)[0] * self.y_sd + self.y_mu


# ---------------------------------------------------------------------------
# 3. Erkunden
# ---------------------------------------------------------------------------


def erkunden(arm, rng, episoden=1500, laenge=20):
    S, A, S2 = [], [], []
    for _ in range(episoden):
        arm.setzen(np.concatenate([rng.uniform(-np.pi, np.pi, 2), rng.uniform(-4, 4, 2)]))
        s = arm.zustand()
        a = rng.uniform(-1, 1, 2)
        for _ in range(laenge):
            a = np.clip(0.7 * a + 0.6 * rng.uniform(-1, 1, 2), -1, 1)
            s2 = arm.schritt(a)
            S.append(s), A.append(a), S2.append(s2)
            s = s2
    return np.array(S), np.array(A), np.array(S2)


# ---------------------------------------------------------------------------
# 4. Planen im Traum (CEM + MPC) und naiver Vergleich
# ---------------------------------------------------------------------------


def planen(modell, zustand, ziel, rng, mu=None, horizont=20, kandidaten=400, runden=4, elite=40):
    if mu is None:
        mu = np.zeros((horizont, 2))
    sigma = np.full((horizont, 2), 0.7)
    for _ in range(runden):
        A = np.clip(mu + sigma * rng.normal(size=(kandidaten, horizont, 2)), -1, 1)
        s = np.repeat(zustand[None], kandidaten, axis=0)
        kosten = np.zeros(kandidaten)
        for t in range(horizont):
            s = modell.vorhersage(s, A[:, t])
            kosten += np.linalg.norm(hand_position(s) - ziel, axis=1)
        kosten += 0.02 * (s[:, 2:] ** 2).sum(1)  # am Ende möglichst ruhig stehen
        beste = A[np.argsort(kosten)[:elite]]
        mu, sigma = beste.mean(0), beste.std(0) + 0.05

    traum = [zustand]
    for t in range(horizont):
        traum.append(modell.vorhersage(traum[-1], mu[t]))
    return mu, hand_position(np.array(traum))


def naiver_regler(zustand, ziel):
    """Zieht die Hand wie an einer Feder zum Ziel (Jacobi-Transponierte).
    Kennt keine Schwerkraft und kein Modell."""
    q1, q2 = zustand[0], zustand[1]
    s1, c1, s12, c12 = np.sin(q1), np.cos(q1), np.sin(q1 + q2), np.cos(q1 + q2)
    J = np.array([[-L1 * s1 - L2 * s12, -L2 * s12],
                  [-L1 * c1 - L2 * c12, -L2 * c12]])
    drehmoment = J.T @ (25.0 * (ziel - hand_position(zustand))) - 1.0 * zustand[2:]
    return drehmoment / np.array([7.0, 2.5])  # in Motorbefehl umrechnen


ZIELE = [np.array(z) for z in ([0.45, 0.35], [-0.35, 0.45], [0.55, -0.15], [0.05, 0.62])]
SCHRITTE_PRO_ZIEL = 60
START = np.array([np.pi / 2, 0.0, 0.0, 0.0])  # Arm hängt senkrecht nach unten


def mission(arm, steuerung):
    arm.setzen(START)
    protokoll = []  # (zustand, ziel, traum oder None)
    for ziel in ZIELE:
        arm.ziel_setzen(ziel)
        for _ in range(SCHRITTE_PRO_ZIEL):
            s = arm.zustand()
            aktion, traum = steuerung(s, ziel)
            protokoll.append((s, ziel, traum))
            arm.schritt(aktion)
    return protokoll


# ---------------------------------------------------------------------------
# Darstellung
# ---------------------------------------------------------------------------


def kugel(szene, pos_xz, rgba, radius=0.018):
    if szene.ngeom >= szene.maxgeom:
        return
    mujoco.mjv_initGeom(
        szene.geoms[szene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([radius, 0, 0]), np.array([pos_xz[0], -0.05, pos_xz[1]]),
        np.eye(3).flatten(), np.asarray(rgba, dtype=np.float32))
    szene.ngeom += 1


def bilder_rendern(arm, protokoll, mit_traum):
    renderer = mujoco.Renderer(arm.model, 480, 480)
    bilder = []
    for s, ziel, traum in protokoll:
        arm.setzen(s)
        arm.ziel_setzen(ziel)
        renderer.update_scene(arm.data, camera="seite")
        if mit_traum and traum is not None:
            for p in traum[1::2]:
                kugel(renderer.scene, p, [0.1, 0.45, 1.0, 0.9])
        bilder.append(renderer.render().copy())
    renderer.close()
    return bilder


def video_schreiben(bilder_wm, bilder_naiv, abst_wm, abst_naiv, datei):
    import imageio_ffmpeg
    from PIL import Image, ImageDraw, ImageFont

    schrift = ImageFont.load_default(size=17)

    breite, hoehe = 2 * 480 + 8, 480
    # 20 Bilder/s = Echtzeit, denn ein Steuerschritt dauert 50 ms
    video = imageio_ffmpeg.write_frames(datei, (breite, hoehe), fps=1 / (SUBSTEPS * 0.01),
                                        codec="libx264", pix_fmt_out="yuv420p", macro_block_size=8)
    video.send(None)
    for i, (a, b) in enumerate(zip(bilder_wm, bilder_naiv)):
        bild = Image.fromarray(np.concatenate([a, np.full((480, 8, 3), 255, np.uint8), b], axis=1))
        d = ImageDraw.Draw(bild)
        d.text((12, 8), f"mit World Model   Abstand {abst_wm[i]:.2f} m", fill=(20, 20, 20), font=schrift)
        d.text((500, 8), f"naiv, ohne Modell   Abstand {abst_naiv[i]:.2f} m", fill=(20, 20, 20), font=schrift)
        d.text((12, 455), "blau = Plan im Traum, rot = Ziel", fill=(20, 70, 200), font=schrift)
        d.text((500, 455), f"Ziel {i // SCHRITTE_PRO_ZIEL + 1} von {len(ZIELE)}", fill=(20, 20, 20), font=schrift)
        video.send(np.asarray(bild).tobytes())
    video.close()


def auswertung_zeichnen(vergleich, abst_wm, abst_naiv, zeige, bilder_wm, bilder_naiv):
    import matplotlib

    if not zeige:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    for (echt, traum), farbe in zip(vergleich, ["#1f77b4", "#2ca02c", "#9467bd"]):
        ax1.plot(echt[:, 0], echt[:, 1], "-", color=farbe, lw=2)
        ax1.plot(traum[:, 0], traum[:, 1], "--", color=farbe, lw=2)
        ax1.plot(*echt[0], "o", color=farbe)
    ax1.add_patch(plt.Circle((0, 0), L1 + L2, fill=False, ls=":", color="#999"))
    ax1.plot(0, 0, "ks")
    ax1.plot([], [], "k-", label="echte Simulation (MuJoCo)")
    ax1.plot([], [], "k--", label="Traum des World Models")
    ax1.set_aspect("equal"), ax1.set_xlim(-0.85, 0.85), ax1.set_ylim(-0.85, 0.85)
    ax1.legend(loc="lower left", fontsize=8)
    ax1.set_title("Träumen: Handbahn bei gleichen Motorbefehlen (1,5 s)")

    t = np.arange(len(abst_wm)) * SUBSTEPS * 0.01
    ax2.plot(t, abst_wm, color="#d62728", lw=2, label="mit World Model")
    ax2.plot(t, abst_naiv, color="#888", lw=1.5, label="naiv, ohne Modell")
    for k in range(1, len(ZIELE)):
        ax2.axvline(k * SCHRITTE_PRO_ZIEL * SUBSTEPS * 0.01, color="#ccc", ls=":")
    ax2.set_xlabel("Zeit [s]"), ax2.set_ylabel("Abstand Hand zum Ziel [m]")
    ax2.set_title("Planen: vier Ziele nacheinander")
    ax2.legend()
    fig.savefig("roboterarm.png", dpi=120)
    print("Bild gespeichert: roboterarm.png")

    if zeige:
        from matplotlib.animation import FuncAnimation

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


# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-show", action="store_true", help="kein Fenster öffnen, nur Dateien schreiben")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    arm = Arm()

    print("1. Erkunden: zufällige Motorbefehle ...")
    S, A, S2 = erkunden(arm, rng)
    print(f"   {len(S)} Beobachtungen gesammelt")

    print("2. Lernen: World Model trainieren ...")
    t0 = time.time()
    modell = WorldModel(rng)
    modell.trainieren(S, A, S2, rng=rng)
    print(f"   fertig in {time.time() - t0:.1f} s")

    print("3. Träumen: Vorstellung vs. Simulation ...")
    vergleich = []
    for start in ([np.pi / 2, 0, 0, 0], [0.3, 1.2, 0, 0], [-0.8, -0.5, 1.0, 0]):
        echt = traum = np.array(start, dtype=float)
        arm.setzen(echt)
        echt_bahn, traum_bahn = [echt], [traum]
        aktionen = np.clip(rng.normal(0, 0.6, (30, 2)) + rng.uniform(-0.5, 0.5, 2), -1, 1)
        for a in aktionen:
            echt = arm.schritt(a)
            traum = modell.vorhersage(traum, a)
            echt_bahn.append(echt), traum_bahn.append(traum)
        e, t = hand_position(np.array(echt_bahn)), hand_position(np.array(traum_bahn))
        abw = np.linalg.norm(e - t, axis=1)
        print(f"   Abweichung der Hand nach 10 Schritten: {abw[10] * 100:.1f} cm, nach 30: {abw[30] * 100:.1f} cm")
        vergleich.append((e, t))

    print("4. Planen: vier Ziele ansteuern ...")
    t0 = time.time()
    plan_speicher = {"mu": None}

    def mit_world_model(s, ziel):
        plan, traum = planen(modell, s, ziel, rng, plan_speicher["mu"])
        plan_speicher["mu"] = np.vstack([plan[1:], plan[-1:]])
        return plan[0], traum

    prot_wm = mission(arm, mit_world_model)
    prot_naiv = mission(arm, lambda s, ziel: (naiver_regler(s, ziel), None))
    print(f"   fertig in {time.time() - t0:.1f} s")

    abst_wm = np.array([np.linalg.norm(hand_position(s) - z) for s, z, _ in prot_wm])
    abst_naiv = np.array([np.linalg.norm(hand_position(s) - z) for s, z, _ in prot_naiv])
    for k in range(len(ZIELE)):
        ende = (k + 1) * SCHRITTE_PRO_ZIEL - 1
        print(f"   Ziel {k + 1}: Restabstand mit World Model {abst_wm[ende] * 100:5.1f} cm, "
              f"naiv {abst_naiv[ende] * 100:5.1f} cm")

    print("Animation rendern ...")
    bilder_wm = bilder_rendern(arm, prot_wm, mit_traum=True)
    bilder_naiv = bilder_rendern(arm, prot_naiv, mit_traum=False)
    video_schreiben(bilder_wm, bilder_naiv, abst_wm, abst_naiv, "roboterarm.mp4")
    print("Video gespeichert: roboterarm.mp4")
    auswertung_zeichnen(vergleich, abst_wm, abst_naiv, not args.no_show, bilder_wm, bilder_naiv)


if __name__ == "__main__":
    main()
