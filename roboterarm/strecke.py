from functools import cache

import mujoco
import numpy as np

L1, L2 = 0.4, 0.35
TEILSCHRITTE = 5
T_A = TEILSCHRITTE * 0.01
TAU_MAX = np.array([7.0, 2.5])
R_HAND = 0.035
R_OBJEKT = 0.045
SCHALE = 0.03
KONTAKTABSTAND = R_HAND + R_OBJEKT
GABELBREITE = 0.10
ZINKENLAENGE = 0.14
ZINKEN_ZU = 0.9
ZINKENMOMENT = 0.15
OBJEKTMASSE = 0.06

XML = f"""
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
    <geom type="plane" size="2 2 .1" pos="0 0 -0.95" material="raster"/>
    <geom type="box" size="2 .01 2" pos="0 0.12 0" material="raster"/>
    <camera name="seite" pos="0 -2.5 0" xyaxes="1 0 0 0 0 1"/>
    <geom type="cylinder" size=".06 .04" pos="0 0.04 0" euler="90 0 0" rgba=".25 .28 .3 1"/>
    <body name="oberarm">
      <joint name="schulter" type="hinge" axis="0 1 0" damping="0.3" armature="0.01"/>
      <geom type="capsule" fromto="0 0 0 {L1} 0 0" size="0.035" mass="1.0" rgba=".35 .4 .45 1"/>
      <body name="unterarm" pos="{L1} 0 0">
        <joint name="ellbogen" type="hinge" axis="0 1 0" damping="0.15" armature="0.005"/>
        <geom type="capsule" fromto="0 0 0 {L2} 0 0" size="0.028" mass="0.6" rgba=".55 .6 .65 1"/>
        <geom name="hand" type="sphere" pos="{L2} 0 0" size="{R_HAND}" mass="0.01" rgba=".15 .6 .3 1"
              contype="1" conaffinity="1"/>
        <geom type="capsule" fromto="{L2} 0 {-GABELBREITE} {L2} 0 {GABELBREITE}" size="0.01" mass="0.03"
              rgba=".25 .28 .3 1"/>
        <body name="zinken_oben" pos="{L2} 0 {GABELBREITE}">
          <joint name="zinken_oben" type="hinge" axis="0 1 0" range="-6 70" limited="true"
                 damping="0.02" armature="0.001"/>
          <geom name="zinken_oben" type="capsule" fromto="0 0 0 {ZINKENLAENGE} 0 0" size="0.008" mass="0.02"
                rgba=".25 .28 .3 1" conaffinity="2"/>
        </body>
        <body name="zinken_unten" pos="{L2} 0 {-GABELBREITE}">
          <joint name="zinken_unten" type="hinge" axis="0 1 0" range="-70 6" limited="true"
                 damping="0.02" armature="0.001"/>
          <geom name="zinken_unten" type="capsule" fromto="0 0 0 {ZINKENLAENGE} 0 0" size="0.008" mass="0.02"
                rgba=".25 .28 .3 1" conaffinity="2"/>
        </body>
      </body>
    </body>
    <body name="objekt">
      <joint type="slide" axis="1 0 0"/>
      <joint type="slide" axis="0 0 1"/>
      <joint type="hinge" axis="0 1 0"/>
      <geom name="objekt" type="sphere" size="{R_OBJEKT}" mass="{OBJEKTMASSE}" rgba="1 0 0 1"
            contype="3" conaffinity="1"/>
      <geom type="sphere" size="{R_OBJEKT + SCHALE}" mass="0" rgba="1 0 0 .15"/>
    </body>
    <body name="wandhalter" mocap="true">
      <geom type="cylinder" size=".012 .01" pos="0 0.1 0" euler="90 0 0" rgba=".2 .2 .2 1"/>
    </body>
  </worldbody>
  <equality>
    <weld name="halterung" body1="objekt" body2="wandhalter"/>
  </equality>
  <actuator>
    <motor joint="schulter" ctrlrange="{-TAU_MAX[0]} {TAU_MAX[0]}" ctrllimited="true"/>
    <motor joint="ellbogen" ctrlrange="{-TAU_MAX[1]} {TAU_MAX[1]}" ctrllimited="true"/>
    <position joint="zinken_oben" kp="1" forcerange="{-ZINKENMOMENT} {ZINKENMOMENT}" forcelimited="true"/>
    <position joint="zinken_unten" kp="1" forcerange="{-ZINKENMOMENT} {ZINKENMOMENT}" forcelimited="true"/>
  </actuator>
</mujoco>
"""

MODELL = mujoco.MjModel.from_xml_string(XML)
DATEN = mujoco.MjData(MODELL)
OBJEKT = MODELL.geom("objekt").id
TASTER = [MODELL.geom(name).id for name in ("hand", "zinken_oben", "zinken_unten")]


def _kontaktkraefte():
    kraft = np.zeros(6)
    kraefte = np.zeros(len(TASTER))
    for i in range(DATEN.ncon):
        kontakt = DATEN.contact[i]
        partner = kontakt.geom2 if kontakt.geom1 == OBJEKT else kontakt.geom1
        if OBJEKT in (kontakt.geom1, kontakt.geom2) and partner in TASTER:
            mujoco.mj_contactForce(MODELL, DATEN, i, kraft)
            kraefte[TASTER.index(partner)] += kraft[0]
    return kraefte


def _zustand_setzen(x, x_G, x_O, objekt):
    DATEN.qpos[:] = np.concatenate([x[:2], x_G[:2], x_O[:3]])
    DATEN.qvel[:] = np.concatenate([x[2:], x_G[2:], x_O[3:]])
    DATEN.mocap_pos[0] = [objekt[0], 0.0, objekt[1]]


def roboterarm(x, x_G, x_O, tau, greifer, objekt, halterung):
    if halterung:
        x_O = np.array([objekt[0], objekt[1], 0.0, 0.0, 0.0, 0.0])
    _zustand_setzen(x, x_G, x_O, objekt)
    DATEN.eq_active[0] = int(halterung)
    zinkenwinkel = greifer * ZINKEN_ZU
    DATEN.ctrl[:2] = np.clip(tau, -TAU_MAX, TAU_MAX)
    DATEN.ctrl[2:] = [zinkenwinkel, -zinkenwinkel]
    kraefte = []
    for _ in range(TEILSCHRITTE):
        mujoco.mj_step(MODELL, DATEN)
        kraefte.append(_kontaktkraefte())
    kraefte = np.array(kraefte)
    x_neu = np.concatenate([DATEN.qpos[:2], DATEN.qvel[:2]])
    x_G_neu = np.concatenate([DATEN.qpos[2:4], DATEN.qvel[2:4]])
    x_O_neu = np.concatenate([DATEN.qpos[4:], DATEN.qvel[4:]])
    q_neu = x_neu[:2]
    F = np.array(kraefte[:, 0].mean())
    F_spitze = np.array(kraefte[:, 0].max())
    F_G = kraefte[:, 1:].mean(0)
    return x_neu, q_neu, x_G_neu, x_O_neu, F, F_spitze, F_G


def hand(q):
    q1 = q[..., 0]
    q12 = q[..., 0] + q[..., 1]
    hand_x = L1 * np.cos(q1) + L2 * np.cos(q12)
    hand_z = -L1 * np.sin(q1) - L2 * np.sin(q12)
    return np.stack([hand_x, hand_z], axis=-1)


def oberflaechenabstand(q, objekt):
    mitte_zu_mitte = np.linalg.norm(hand(q) - objekt, axis=-1)
    return mitte_zu_mitte - KONTAKTABSTAND


def gelenkwinkel(p, seite, l2=L2):
    abstand_quadrat = p[0] ** 2 + p[1] ** 2
    cos_ellbogen = (abstand_quadrat - L1**2 - l2**2) / (2 * L1 * l2)
    ellbogen = seite * np.arccos(np.clip(cos_ellbogen, -1, 1))
    richtung = np.arctan2(p[1], p[0])
    versatz = np.arctan2(l2 * np.sin(ellbogen), L1 + l2 * np.cos(ellbogen))
    schulter = richtung - versatz
    return np.array([-schulter, -ellbogen])


def ellbogenseite(q):
    return 1 if q[1] <= 0 else -1


@cache
def _renderer():
    return mujoco.Renderer(MODELL, 480, 480)


def kamera(x, x_G, x_O, objekt, punkte=()):
    _zustand_setzen(x, x_G, x_O, objekt)
    mujoco.mj_forward(MODELL, DATEN)
    renderer = _renderer()
    renderer.update_scene(DATEN, camera="seite")
    szene = renderer.scene
    kugel = mujoco.mjtGeom.mjGEOM_SPHERE
    radius = np.array([0.018, 0, 0])
    drehung = np.eye(3).flatten()
    farbe = np.array([0.1, 0.45, 1.0, 0.9], np.float32)
    for p in punkte:
        if szene.ngeom < szene.maxgeom:
            ort = np.array([p[0], -0.05, p[1]])
            geom = szene.geoms[szene.ngeom]
            mujoco.mjv_initGeom(geom, kugel, radius, ort, drehung, farbe)
            szene.ngeom += 1
    return renderer.render().copy()
