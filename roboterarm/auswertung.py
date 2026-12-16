import numpy as np
from matplotlib.figure import Figure

from .blockschaltbilder import F_MAX, F_MIN, FERTIG, GREIFEN, HALTETAKTE, KONTAKT, SCHRITTNAMEN, TRAGEN
from .strecke import T_A, hand, kamera, oberflaechenabstand

VARIANTEN = (
    ("A: PID je Gelenk", "#888"),
    ("B: MPC mit Weltmodell", "#d62728"),
)


def versuche(verlauf):
    versuch = verlauf["ablauf"][:, 0]
    schritt = verlauf["ablauf"][:, 1]
    beruehrt = verlauf["ablauf"][:, 4]
    geliefert = verlauf["ablauf"][:, 5]
    ergebnisse = []
    for nummer in np.unique(versuch):
        im_versuch = np.flatnonzero(versuch == nummer)
        if schritt[im_versuch[0]] == FERTIG:
            continue
        danach = min(im_versuch[-1] + 1, len(versuch) - 1)
        im_kontakt = (versuch == nummer) & (schritt == KONTAKT)
        mit_gabel = (versuch == nummer) & np.isin(schritt, (GREIFEN, TRAGEN))
        ergebnisse.append({
            "beruehrt": beruehrt[danach] > beruehrt[im_versuch[0]],
            "geliefert": geliefert[danach] > geliefert[im_versuch[0]],
            "spitzenkraft": verlauf["F_spitze"][im_kontakt].max(initial=0.0),
            "haltekraft": verlauf["F"][im_kontakt][-HALTETAKTE:].mean() if im_kontakt.any() else 0.0,
            "greifkraft": verlauf["F_G"][mit_gabel].max(initial=0.0),
            "handkraft_gabel": verlauf["F_spitze"][mit_gabel].max(initial=0.0),
        })
    return ergebnisse


def kamerabild(verlauf, k):
    punkte = ()
    if "x_M_opt" in verlauf:
        punkte = hand(verlauf["x_M_opt"][k][:, :2])
    return kamera(verlauf["x"][k], verlauf["x_G"][k], verlauf["x_O"][k], verlauf["objekt"][k], punkte)


def bild_speichern(verlaeufe, datei):
    fig = Figure(figsize=(13, 6), layout="constrained")
    ax1, ax2 = fig.subplots(2, 1, sharex=True)
    t = np.arange(len(verlaeufe[0]["F"])) * T_A

    ax1.axhspan(F_MIN, F_MAX, color="#2ca02c", alpha=0.15, label=f"Kraftband {F_MIN}–{F_MAX} N")
    for verlauf, (name, farbe) in zip(verlaeufe, VARIANTEN):
        ax1.plot(t, verlauf["F"], color=farbe, lw=1.2, label=f"{name}: Hand")
        ax1.plot(t, verlauf["F_G"].max(1), ":", color=farbe, lw=1.2, label=f"{name}: Zinken")
    ax1.set_ylim(0, 5 * F_MAX)
    ax1.set_ylabel("Kontaktkraft [N]")
    ax1.legend(loc="upper right", fontsize=8)
    ax1.set_title("Berühren, Greifen, Tragen: Kontaktkräfte und Abstand zum Objekt")

    for verlauf, (name, farbe) in zip(verlaeufe, VARIANTEN):
        abstand_cm = oberflaechenabstand(verlauf["q"], verlauf["x_O"][:, :2]) * 100
        ax2.plot(t, abstand_cm, color=farbe, lw=1.2, label=name)
    ax2.axhline(0, color="k", lw=0.8)
    ax2.set_xlabel("Zeit [s]")
    ax2.set_ylabel("Abstand Hand–Objekt [cm]")
    ax2.legend(loc="upper right", fontsize=8)

    fig.savefig(datei, dpi=120)
    print(f"Bild gespeichert: {datei}")


def video_speichern(verlaeufe, datei):
    import imageio_ffmpeg
    from PIL import Image, ImageDraw, ImageFont

    schrift = ImageFont.load_default(size=17)
    schwarz, blau = (20, 20, 20), (20, 70, 200)
    trenner = np.full((480, 8, 3), 255, np.uint8)
    breite = len(verlaeufe) * 488 - 8

    video = imageio_ffmpeg.write_frames(datei, (breite, 480), fps=1 / T_A, codec="libx264",
                                        pix_fmt_out="yuv420p", macro_block_size=8)
    video.send(None)
    for k in range(len(verlaeufe[0]["F"])):
        teile = []
        for verlauf in verlaeufe:
            teile += [kamerabild(verlauf, k), trenner]
        bild = Image.fromarray(np.concatenate(teile[:-1], axis=1))
        d = ImageDraw.Draw(bild)
        for n, (verlauf, (name, _)) in enumerate(zip(verlaeufe, VARIANTEN)):
            versuch, schritt, _, _, _, geliefert = verlauf["ablauf"][k]
            links = n * 488 + 12
            d.text((links, 8), name, fill=schwarz, font=schrift)
            d.text((links, 30), f"F = {verlauf['F'][k]:4.2f} N", fill=schwarz, font=schrift)
            d.text((links, 433), f"Versuch {int(versuch) + 1}: {SCHRITTNAMEN[int(schritt)]}", fill=schwarz,
                   font=schrift)
            d.text((links, 455), f"Geliefert: {int(geliefert)}", fill=schwarz, font=schrift)
        d.text((500 + 200, 455), "blau = Vorhersage x_M", fill=blau, font=schrift)
        video.send(np.asarray(bild).tobytes())
    video.close()
    print(f"Video gespeichert: {datei}")
