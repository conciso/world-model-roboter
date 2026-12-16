import numpy as np

from .strecke import TAU_MAX

SKALA_DQ = 5.0
SKALA_DELTA = np.array([0.2, 0.2, 2.0, 2.0])


def merkmale(x, tau):
    q = x[..., :2]
    dq = x[..., 2:]
    return np.concatenate([np.sin(q), np.cos(q), dq / SKALA_DQ, tau / TAU_MAX], axis=-1)


def _vorwaerts(netz, a):
    aktivierungen = [a]
    for i, (W, b) in enumerate(netz):
        a = a @ W + b
        if i < len(netz) - 1:
            a = np.tanh(a)
        aktivierungen.append(a)
    return a, aktivierungen


def _rueckwaerts(netz, aktivierungen, grad):
    grads = []
    for i in reversed(range(len(netz))):
        grad_W = aktivierungen[i].T @ grad
        grad_b = grad.sum(0)
        grads = [grad_W, grad_b] + grads
        if i > 0:
            W = netz[i][0]
            grad = (grad @ W.T) * (1 - aktivierungen[i] ** 2)
    return grads


def weltmodell_init(rng, groessen=(8, 128, 128, 4)):
    netz = []
    for n_ein, n_aus in zip(groessen[:-1], groessen[1:]):
        W = rng.normal(0, np.sqrt(1 / n_ein), (n_ein, n_aus))
        b = np.zeros(n_aus)
        netz.append([W, b])
    params = [p for schicht in netz for p in schicht]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    return netz, m, v, 0


def vorhersage(netz, x, tau):
    delta_norm = _vorwaerts(netz, merkmale(x, tau))[0]
    return x + delta_norm * SKALA_DELTA


def weltmodell(theta, x_K, u_K):
    netz = theta[0]
    x_M = x_K
    vorhersagen = []
    for t in range(u_K.shape[1]):
        x_M = vorhersage(netz, x_M, u_K[:, t])
        vorhersagen.append(x_M)
    return np.stack(vorhersagen, axis=1)


def _adam_schritt(theta, x, tau, x_plus, lr):
    netz, m, v, schritt = theta
    ziel = (x_plus - x) / SKALA_DELTA
    y, aktivierungen = _vorwaerts(netz, merkmale(x, tau))
    fehler = y - ziel
    grads = _rueckwaerts(netz, aktivierungen, 2 * fehler / len(x))
    schritt += 1
    params = [p for schicht in netz for p in schicht]
    p_neu, m_neu, v_neu = [], [], []
    for p, g, mi, vi in zip(params, grads, m, v):
        mi = 0.9 * mi + 0.1 * g
        vi = 0.999 * vi + 0.001 * g * g
        m_dach = mi / (1 - 0.9**schritt)
        v_dach = vi / (1 - 0.999**schritt)
        p_neu.append(p - lr * m_dach / (np.sqrt(v_dach) + 1e-8))
        m_neu.append(mi)
        v_neu.append(vi)
    netz_neu = [p_neu[i : i + 2] for i in range(0, len(p_neu), 2)]
    return netz_neu, m_neu, v_neu, schritt


def datenpuffer(rng, P, theta, tau, x_plus, schritte=10, batch=128, lr=2e-3):
    zustaende, stellgroessen = P
    P_neu = (zustaende + [x_plus], stellgroessen + [tau])
    X = np.array(P_neu[0])
    T = np.array(P_neu[1])
    theta_neu = theta
    for _ in range(schritte):
        idx = rng.integers(0, len(T), batch)
        theta_neu = _adam_schritt(theta_neu, X[idx], T[idx], X[idx + 1], lr)
    return P_neu, theta_neu
