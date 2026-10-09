# /// script
# requires-python = ">=3.10"
# dependencies = ["mujoco", "numpy", "matplotlib", "imageio-ffmpeg"]
# ///
"""Startet das Roboterarm-Beispiel aus dem Paket roboterarm/.

Start:  uv run start_roboterarm.py            (Animation im Fenster + MP4 + PNG)
        uv run start_roboterarm.py --no-show  (nur Dateien schreiben)
"""

from roboterarm.__main__ import main

if __name__ == "__main__":
    main()
