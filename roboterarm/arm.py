import mujoco
import numpy as np

from .kinematik import Kinematik


class Arm:
    """Die echte Welt: dünne Hülle um das MuJoCo-Modell. zustand = (q1, q2, dq1, dq2)."""

    _SUBSTEPS = 5  # 5 x 10 ms = 50 ms pro Steuerschritt
    _SCHRITTDAUER = _SUBSTEPS * 0.01
    _GETRIEBE = (7.0, 2.5)  # Übersetzung der Motoren an Schulter und Ellbogen

    _L1, _L2 = Kinematik.armlaengen()
    _XML = f"""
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
      <geom type="capsule" fromto="0 0 0 {_L1} 0 0" size="0.035" mass="1.0" rgba=".35 .4 .45 1"/>
      <body name="unterarm" pos="{_L1} 0 0">
        <joint name="ellbogen" type="hinge" axis="0 1 0" damping="0.15" armature="0.005"/>
        <geom type="capsule" fromto="0 0 0 {_L2} 0 0" size="0.028" mass="0.6" rgba=".55 .6 .65 1"/>
        <site name="hand" pos="{_L2} 0 0" size="0.035" rgba=".15 .6 .3 1"/>
      </body>
    </body>
    <body name="ziel" mocap="true" pos="0.3 0 0.3">
      <geom type="sphere" size="0.045" rgba="1 0 0 .8"/>
    </body>
  </worldbody>
  <actuator>
    <motor joint="schulter" gear="{_GETRIEBE[0]}" ctrlrange="-1 1" ctrllimited="true"/>
    <motor joint="ellbogen" gear="{_GETRIEBE[1]}" ctrlrange="-1 1" ctrllimited="true"/>
  </actuator>
</mujoco>
"""

    @staticmethod
    def schrittdauer():
        """Dauer eines Steuerschritts in s."""
        return Arm._SCHRITTDAUER

    @staticmethod
    def getriebe():
        """Übersetzung der Motoren an Schulter und Ellbogen."""
        return Arm._GETRIEBE

    def __init__(self):
        self._model = mujoco.MjModel.from_xml_string(self._XML)
        self._data = mujoco.MjData(self._model)

    def setzen(self, zustand):
        self._data.qpos[:] = zustand[:2]
        self._data.qvel[:] = zustand[2:]
        mujoco.mj_forward(self._model, self._data)

    def zustand(self):
        return np.concatenate([self._data.qpos, self._data.qvel]).copy()

    def schritt(self, aktion):
        self._data.ctrl[:] = np.clip(aktion, -1, 1)
        for _ in range(self._SUBSTEPS):
            mujoco.mj_step(self._model, self._data)
        return self.zustand()

    def ziel_setzen(self, ziel):
        self._data.mocap_pos[0] = [ziel[0], 0.0, ziel[1]]

    def hand(self):
        return self._data.site_xpos[0][[0, 2]].copy()

    def renderer_erzeugen(self, groesse):
        return mujoco.Renderer(self._model, groesse, groesse)

    def szene_aktualisieren(self, renderer, kamera="seite"):
        renderer.update_scene(self._data, camera=kamera)
