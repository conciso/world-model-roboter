import numpy as np

from .strecke import T_A, TAU_MAX

KP = np.array([20.0, 8.0])
KI = np.array([20.0, 8.0])
KD = np.array([2.0, 0.2])
E_I_MAX = 0.3
F_SOLL = 0.5
V_TASTEN = 0.01
K_F = V_TASTEN / F_SOLL
FAHRT, ANNAEHERN, TASTEN = 0, 1, 2
GEWICHT_SPRUNG = 0.0


def pid_je_gelenk(e, e_I, e_alt, kp=KP, ki=KI, kd=KD):
    e_I_neu = np.clip(e_I + T_A * e, -E_I_MAX, E_I_MAX)
    de = (e - e_alt) / T_A
    tau = kp * e + ki * e_I_neu + kd * de
    return tau, e_I_neu, e


def kraftregler(F, k_f=K_F):
    return k_f * (F_SOLL - F)


def mpc_kandidaten(rng, anteil, x, U, kandidaten=400, streuung=0.4):
    rauschen = rng.normal(size=(kandidaten, *U.shape)) * streuung * anteil * TAU_MAX
    u_K = np.clip(U + rauschen, -TAU_MAX, TAU_MAX)
    u_K[0] = U
    x_K = np.repeat(x[None], kandidaten, axis=0)
    return x_K, u_K


def _bester_plan(u_K, x_M, q_soll, tau_alt, elite=40):
    q_M = x_M[..., :2]
    dq_M = x_M[..., 2:]
    start = np.broadcast_to(tau_alt, (len(u_K), 1, 2))
    verlauf = np.concatenate([start, u_K], axis=1)
    spruenge = np.diff(verlauf, axis=1) / TAU_MAX
    kosten = ((q_M - q_soll) ** 2).sum(axis=(1, 2))
    kosten += 0.01 * (dq_M[:, -1] ** 2).sum(1)
    kosten += GEWICHT_SPRUNG * (spruenge**2).sum(axis=(1, 2))
    rangfolge = np.argsort(kosten)
    beste = u_K[rangfolge[:elite]]
    return beste.mean(0), rangfolge


def mpc_verfeinern(u_K, x_M, q_soll, tau_alt):
    plan, _ = _bester_plan(u_K, x_M, q_soll, tau_alt)
    return plan


def mpc_auswahl(u_K, x_M, q_soll, tau_alt):
    plan, rangfolge = _bester_plan(u_K, x_M, q_soll, tau_alt)
    tau = plan[0]
    U_neu = np.vstack([plan[1:], plan[-1:]])
    x_M_opt = x_M[rangfolge[0]]
    return tau, U_neu, x_M_opt
