"""Distributional predictive-dependency statistics and gradient-free compiler.

Samples are rows. Cov(H,Z) has shape [d_h,d_z]; W has shape [d_y,d_h].
Stationarity gives Delta (A A^T + lambda R + gamma I) = B A^T.
The trust-region step is radial scaling of that solution (not the exact
constrained optimum). No sample-output interpolation or autograd is used.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg as la


def cov(x, y=None):
    x = np.asarray(x, dtype=np.float64)
    y = x if y is None else np.asarray(y, dtype=np.float64)
    return (x - x.mean(0)).T @ (y - y.mean(0)) / max(1, len(x) - 1)


def shrink(s, strength=0.1):
    scale = max(float(np.trace(s) / len(s)), 1e-10)
    return (1 - strength) * s + strength * scale * np.eye(len(s))


def invsqrt(s):
    values, vectors = la.eigh(s)
    return (vectors / np.sqrt(np.maximum(values, 1e-10))) @ vectors.T


def coupling(h, z, lh=None, lz=None):
    lh = invsqrt(shrink(cov(h))) if lh is None else lh
    lz = invsqrt(shrink(cov(z))) if lz is None else lz
    return lh @ cov(h, z) @ lz


def cosine(a, b):
    return float(np.sum(a * b) / max(la.norm(a) * la.norm(b), 1e-20))


def overlap(a, b):
    return float(la.norm(a.T @ b, "fro") ** 2 / a.shape[1])


def spectrum(h, z):
    singular = la.svdvals(coupling(h, z))
    return dict(
        top=float(singular[0]),
        top8_sum=float(singular[:8].sum()),
        squared_energy=float(np.sum(singular**2)),
        cross_covariance_norm=float(la.norm(cov(h, z))),
        values=singular.tolist(),
    )


def consensus(matrices, rank):
    us, vs = [], []
    for matrix in matrices:
        u, _, vt = la.svd(matrix, full_matrices=False)
        us.append(u[:, :rank])
        vs.append(vt.T[:, :rank])
    ph = sum(u @ u.T for u in us) / len(us)
    pz = sum(v @ v.T for v in vs) / len(vs)
    _, uh = la.eigh(ph)
    _, vz = la.eigh(pz)
    ustar, vstar = uh[:, -rank:], vz[:, -rank:]
    pairs = [(i, j) for i in range(len(us)) for j in range(i)]
    uh_joint = la.svd(np.concatenate(matrices, axis=1), full_matrices=False)[0][:, :rank]
    vz_joint = la.svd(np.concatenate(matrices, axis=0), full_matrices=False)[2].T[:, :rank]
    return (
        ustar,
        vstar,
        dict(
            h_overlap=float(np.mean([overlap(us[i], us[j]) for i, j in pairs])),
            z_overlap=float(np.mean([overlap(vs[i], vs[j]) for i, j in pairs])),
            h_mean_angle=float(
                np.mean([np.degrees(la.subspace_angles(us[i], us[j])).mean() for i, j in pairs])
            ),
            z_mean_angle=float(
                np.mean([np.degrees(la.subspace_angles(vs[i], vs[j])).mean() for i, j in pairs])
            ),
            joint_h_overlap=overlap(ustar, uh_joint),
            joint_z_overlap=overlap(vstar, vz_joint),
        ),
    )


def compile_moments(w, hf, zf, hr, zr, v, rho, retain_lambda=10.0, gamma=1e-3):
    if not 0 < rho <= 0.01:
        raise ValueError("first-stage rho must be in (0, 0.01]")
    w = np.asarray(w, dtype=np.float64)
    cf, cr = cov(hf, zf), cov(hr, zr)
    a = cf @ v
    b = w @ (cr - cf) @ v
    r = shrink(cov(hr))
    m = a @ a.T + retain_lambda * r + gamma * np.eye(w.shape[1])
    factor = la.cho_factor(m, lower=True)
    delta = b @ la.cho_solve(factor, a).T
    unconstrained = float(la.norm(delta) / la.norm(w))
    delta *= min(1.0, rho / max(unconstrained, 1e-30))

    def objective(d):
        return float(
            la.norm(d @ a - b) ** 2 + retain_lambda * np.sum((d @ r) * d) + gamma * la.norm(d) ** 2
        )

    return delta, dict(
        unconstrained_norm=unconstrained,
        applied_norm=float(la.norm(delta) / la.norm(w)),
        objective_before=objective(np.zeros_like(delta)),
        objective_after=objective(delta),
        condition_estimate=float(np.linalg.cond(m)),
    )
