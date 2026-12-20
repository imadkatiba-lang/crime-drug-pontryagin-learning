"""Discrete-time crime-drug model (corrected from Boutayeb et al., 2025) and discrete Pontryagin solver.

State x = (S, SD, I, P, R) as population fractions; controls c = (u, v, w):
  u  treatment: S^D -> S (treated users return to the general population)
  v  post-release reintegration: multiplies relapse d2*R and direct reoffending rho*R by (1 - v)
  w  prevention: multiplies recruitment a1*S*I and a2*S^D*I by (1 - w)
Cost J = sum_i (aI*I_i + 1/2 (A u_i^2 + B v_i^2 + C w_i^2)) + aI*I_N with aI = 10, A = B = 0.5, C = 2.
A reward on R (aR > 0) is not used: with reoffending from R it pushes the population into R and increases crime.
"""
import numpy as np

NOMINAL = dict(a1=0.15, a2=0.45, th=0.20, beta=0.05, gam=0.03, lam=0.02, d1=0.02, d2=0.04)
X0 = np.array([0.90, 0.05, 0.03, 0.01, 0.01])
N_STEPS = 60                     # horizon (months)
UMAX = np.array([0.3, 0.9, 0.5]) # upper bounds of the controls u, v, w
COST = dict(aI=10.0, aR=0.0, A=0.5, B=0.5, C=2.0)

def step(x, c, p):
    S, SD, I, P, R = x
    u, v, w = c
    e, f = 1 - w, 1 - v
    rec1 = p['a1'] * e * S * I; rec2 = p['a2'] * e * SD * I
    rel = p['d2'] * f * R
    ro = p.get('rho', 0.0) * f * R       # direct reoffending R -> I, reduced by v
    return np.array([
        S - rec1 - p['th']*S*SD + p['d1']*R + u*SD,
        SD - rec2 + p['th']*S*SD + rel - u*SD,
        I + rec1 + rec2 - (p['lam'] + p['beta'])*I + ro,
        P + p['beta']*I - p['gam']*P,
        R + p['gam']*P - p['d1']*R - rel + p['lam']*I - ro,
    ])

def jac_x(x, c, p):
    S, SD, I, P, R = x
    u, v, w = c
    e, f = 1 - w, 1 - v
    a1, a2, th, b, g, l, d1, d2 = (p[k] for k in ['a1','a2','th','beta','gam','lam','d1','d2'])
    r = p.get('rho', 0.0)
    return np.array([
        [1 - a1*e*I - th*SD, -th*S + u, -a1*e*S, 0, d1],
        [th*SD, 1 - a2*e*I + th*S - u, -a2*e*SD, 0, d2*f],
        [a1*e*I, a2*e*I, 1 + a1*e*S + a2*e*SD - (l+b), 0, r*f],
        [0, 0, b, 1 - g, 0],
        [0, 0, l, g, 1 - d1 - d2*f - r*f],
    ])

def jac_c(x, c, p):
    S, SD, I, P, R = x
    d2, r = p['d2'], p.get('rho', 0.0)
    rec1, rec2 = p['a1']*S*I, p['a2']*SD*I
    # columns: u, v, w
    return np.array([
        [SD, 0, rec1],
        [-SD, -d2*R, rec2],
        [0, -r*R, -(rec1 + rec2)],
        [0, 0, 0],
        [0, (d2 + r)*R, 0],
    ])

def running_cost(x, c):
    k = COST
    return k['aI']*x[2] - k['aR']*x[4] + 0.5*(k['A']*c[0]**2 + k['B']*c[1]**2 + k['C']*c[2]**2)

def terminal_cost(x):
    return COST['aI']*x[2] - COST['aR']*x[4]

def simulate(controls_fn, p=NOMINAL, x0=X0, n=N_STEPS, noise=None, rng=None):
    """controls_fn(i, x) -> c. Returns trajectory, controls and cost J."""
    xs = [np.array(x0, float)]; cs = []; J = 0.0
    for i in range(n):
        c = np.clip(np.asarray(controls_fn(i, xs[-1]), float), 0, UMAX)
        J += running_cost(xs[-1], c)
        xn = step(xs[-1], c, p)
        if noise is not None:  # multiplicative log-normal noise on the state, renormalised
            xn = np.maximum(xn * np.exp(noise * rng.standard_normal(5)), 0); xn /= xn.sum()
        xs.append(xn); cs.append(c)
    J += terminal_cost(xs[-1])
    return np.array(xs), np.array(cs), J

def pmp_solve(p=NOMINAL, x0=X0, n=N_STEPS, iters=2000, relax=0.5, tol=1e-10, C0=None):
    """Forward-backward sweep for the discrete maximum principle.
    Adjoint: lam_i = dL/dx_i + Fx_i^T lam_{i+1}, lam_N = dphi/dx_N.
    Optimality: c_i = proj_[0,UMAX]( - Fc_i^T lam_{i+1} / diag(A,B,C) )."""
    W = np.array([COST['A'], COST['B'], COST['C']])
    dLdx = np.array([0, 0, COST['aI'], 0, -COST['aR']])
    C = np.zeros((n, 3)) if C0 is None else np.array(C0, float)
    for it in range(iters):
        xs, _, J = simulate(lambda i, x: C[i], p, x0, n)
        lam = np.zeros((n + 1, 5)); lam[n] = dLdx
        for i in range(n - 1, -1, -1):
            lam[i] = dLdx + jac_x(xs[i], C[i], p).T @ lam[i + 1]
        Cnew = np.array([np.clip(-(jac_c(xs[i], C[i], p).T @ lam[i + 1]) / W, 0, UMAX) for i in range(n)])
        err = np.abs(Cnew - C).max()
        C = relax * Cnew + (1 - relax) * C
        if err < tol: break
    if err >= tol and relax > 0.1 and C0 is None:      # not converged: stronger relaxation
        return pmp_solve(p, x0, n, iters, relax / 2, tol, None)
    xs, _, J = simulate(lambda i, x: C[i], p, x0, n)
    return C, xs, J, lam, it

def kkt_residual(C, p=NOMINAL, x0=X0, n=N_STEPS):
    """Pontryagin residual ||c - proj(c - grad_c H)||_inf; zero if and only if c satisfies the PMP conditions."""
    W = np.array([COST['A'], COST['B'], COST['C']])
    dLdx = np.array([0, 0, COST['aI'], 0, -COST['aR']])
    xs, _, _ = simulate(lambda i, x: C[i], p, x0, n)
    lam = np.zeros((n + 1, 5)); lam[n] = dLdx
    for i in range(n - 1, -1, -1):
        lam[i] = dLdx + jac_x(xs[i], C[i], p).T @ lam[i + 1]
    g = np.array([W * C[i] + jac_c(xs[i], C[i], p).T @ lam[i + 1] for i in range(n)])
    return np.abs(C - np.clip(C - g, 0, UMAX)).max()
