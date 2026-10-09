import mujoco
import numpy as np


class SzenenRenderer:
    """Rendert ein Missionsprotokoll mit MuJoCo zu Einzelbildern."""

    TRAUMFARBE = [0.1, 0.45, 1.0, 0.9]

    def __init__(self, arm, groesse=480):
        self.arm = arm
        self.groesse = groesse

    @staticmethod
    def _kugel(szene, pos_xz, rgba, radius=0.018):
        if szene.ngeom >= szene.maxgeom:
            return
        mujoco.mjv_initGeom(
            szene.geoms[szene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([radius, 0, 0]), np.array([pos_xz[0], -0.05, pos_xz[1]]),
            np.eye(3).flatten(), np.asarray(rgba, dtype=np.float32))
        szene.ngeom += 1

    def bilder(self, protokoll, mit_traum):
        renderer = mujoco.Renderer(self.arm.model, self.groesse, self.groesse)
        bilder = []
        for s, ziel, traum in protokoll:
            self.arm.setzen(s)
            self.arm.ziel_setzen(ziel)
            renderer.update_scene(self.arm.data, camera="seite")
            if mit_traum and traum is not None:
                for p in traum[1::2]:
                    self._kugel(renderer.scene, p, self.TRAUMFARBE)
            bilder.append(renderer.render().copy())
        renderer.close()
        return bilder
