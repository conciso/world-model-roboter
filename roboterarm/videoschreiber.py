import numpy as np

from .arm import Arm
from .mission import Mission


class VideoSchreiber:
    """Schreibt beide Läufe nebeneinander als MP4, mit Beschriftung."""

    def __init__(self, datei):
        self._datei = datei

    def schreiben(self, bilder_wm, bilder_naiv, abst_wm, abst_naiv):
        import imageio_ffmpeg
        from PIL import Image, ImageDraw, ImageFont

        schrift = ImageFont.load_default(size=17)

        breite, hoehe = 2 * 480 + 8, 480
        # 20 Bilder/s = Echtzeit, denn ein Steuerschritt dauert 50 ms
        video = imageio_ffmpeg.write_frames(self._datei, (breite, hoehe), fps=1 / Arm.schrittdauer(),
                                            codec="libx264", pix_fmt_out="yuv420p", macro_block_size=8)
        video.send(None)
        for i, (a, b) in enumerate(zip(bilder_wm, bilder_naiv)):
            bild = Image.fromarray(np.concatenate([a, np.full((480, 8, 3), 255, np.uint8), b], axis=1))
            d = ImageDraw.Draw(bild)
            d.text((12, 8), f"mit World Model   Abstand {abst_wm[i]:.2f} m", fill=(20, 20, 20), font=schrift)
            d.text((500, 8), f"naiv, ohne Modell   Abstand {abst_naiv[i]:.2f} m", fill=(20, 20, 20), font=schrift)
            d.text((12, 455), "blau = Plan im Traum, rot = Ziel", fill=(20, 70, 200), font=schrift)
            d.text((500, 455), f"Ziel {i // Mission.schritte_pro_ziel() + 1} von {Mission.anzahl_ziele()}",
                   fill=(20, 20, 20), font=schrift)
            video.send(np.asarray(bild).tobytes())
        video.close()
