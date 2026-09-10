"""
foodweb_ecopath.py
===================

Toolbox for analysing a trophic network parameterised from Ecopath output,
under the Lotka-Volterra model

    dN_i/dt = N_i ( r_i - C_i N_i + sum_{j != i} A_ij N_j )

written as  dN/dt = N o (r + M N)  with  M = A - diag(C),
so that  N* = -M^{-1} r  and  V = -M^{-1},  V_ij = dN_i*/dr_j.

The module covers four steps:

1. READING + RECONSTRUCTION  (`load_ecosystem`)
   The per-species CSVs give, for each species: trophic level TL, biomass B,
   total consumption Q, conversion efficiency e = P/Q, production P, and the
   net interspecific effect  Int_i = sum_{j != i} A_ij B_j.
   They do NOT give the diet matrix, hence not the individual A_ij.
   `reconstruct_flows` reconstructs a flow matrix F_ij (biomass of j eaten by
   i per unit time) by maximum entropy under the constraints:
     - row sums    : sum_j F_ij = Q_i        (i's total consumption)
     - column sums : sum_i F_ij = M2_j       (j's predation mortality)
     - row mean    : sum_j (F_ij/Q_i) TL_j = TL_i - 1   (trophic consistency)
   with a "mass action x trophic proximity" prior.
   M2_j follows exactly from the data:  M2_j = e_j Q_j - Int_j B_j.

2. ALGEBRA AND DYNAMICS  (`compute_V`, `simulate_dynamics`, `removal_equilibrium`, ...)

3. CONTROL INDICES  (`self_control`, `Lambda_global`, `sensitivity_flux`,
   `control_decomposition`, `lambda_direct_matrix`, `lambda_realized_matrix`)

4. READING THE ECOBASE EXTRACTION FORMAT  (`load_ecobase`)
   For food webs already extracted from EcoBase by `ecobase_extraction.py`
   (per-species CSV + alpha_ij matrix): no reconstruction is needed there,
   since the interaction matrix comes directly from Ecopath's own diet data.

Sign convention (same as the original notebook):
   A_ij > 0  <=>  j benefits i   (j is prey for i)
   A_ij < 0  <=>  j harms i      (j is a predator of i)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

EPS = 1e-300
_TINY = 1e-12

__all__ = [
    "read_ecopath_csv", "reconstruct_flows", "flows_to_interactions",
    "build_model", "load_ecosystem",
    "compute_V", "equilibrium_and_stability", "relaxation_time",
    "trophic_levels_flow", "simulate_dynamics",
    "removal_equilibrium", "simulate_removal_dynamics",
    "lambda_direct_matrix", "lambda_realized_matrix",
    "self_control", "Lambda_global",
    "sensitivity_flux", "sensitivity_flux_matrix", "control_decomposition",
    "ensemble_indices", "load_ecobase",
]


# =====================================================================
# 1. DATA LOADING AND NETWORK RECONSTRUCTION (single-CSV Ecopath format)
# =====================================================================

def read_ecopath_csv(path):
    """Read an Ecopath-format CSV and derive the flow margins from it.

    Returns a dict with species, TL, B, Q, e, Int (net interspecific effect
    given by the file), gain = e*Q (production coming from predation), and
    M2 = gain - Int*B (total predation mortality, as a biomass flow).

    Negative Q values (detritus pools such as "Marine snow (POC)") are
    clamped to 0: these compartments do not consume any modelled species.
    """
    df = pd.read_csv(path)
    species = df["Species"].astype(str).to_numpy()
    TL = df["TL"].to_numpy(float)
    B = df["Biomass"].to_numpy(float)

    Q = np.nan_to_num(df["Q"].to_numpy(float), nan=0.0)
    Q = np.where(Q < 0, 0.0, Q)                     # detritus: no consumption
    e = np.nan_to_num(df["e"].to_numpy(float), nan=0.0)   # e = NaN for producers
    Int = df["Interspecific_effect"].to_numpy(float)

    gain = e * Q                                     # production coming from predation
    M2 = gain - Int * B                              # predation mortality (flow)
    M2_negative = M2 < 0
    M2 = np.maximum(M2, 0.0)

    return dict(df=df, species=species, TL=TL, B=B, Q=Q, e=e, Int=Int,
                gain=gain, M2=M2, M2_negative=M2_negative)


def _ipf_with_tl(TL, B, Q, M2, support=None, sigma=0.6, n_iter=4000, tol=1e-12, tilt=None):
    """Core of the reconstruction: IPF (Sinkhorn) with a per-row exponential
    tilt so the trophic level is matched as well.

    An extra pseudo-prey (last column) at trophic level 1 absorbs the share
    of consumption that does not come from a modelled species (detritus,
    import): that is the difference sum(Q) - sum(M2), which is non-negative.
    """
    S = len(TL)
    slack_tot = Q.sum() - M2.sum()
    if slack_tot < -1e-9 * max(Q.sum(), 1.0):
        raise ValueError("sum(Q) < sum(M2): incompatible margins")
    slack_tot = max(slack_tot, 0.0)

    TLx = np.append(TL, 1.0)
    Bx = np.append(B, np.median(B))
    col_tgt = np.append(M2, slack_tot)

    allowed = TL[:, None] > TLx[None, :] + 1e-9        # only eat something strictly lower
    prior = np.where(allowed,
                     Bx[None, :] * np.exp(-0.5 * ((TL[:, None] - 1.0 - TLx[None, :]) / sigma) ** 2),
                     0.0)
    if tilt is not None:                                # ensemble perturbation
        prior = prior * tilt
    prior[Q <= 0, :] = 0.0
    prior[:, col_tgt <= 0] = 0.0
    if support is not None:
        keep = np.concatenate([support, np.ones((S, 1), bool)], axis=1)
        prior = np.where(keep, prior, 0.0)

    theta = np.zeros(S)
    v = np.ones(S + 1)
    rows_active = np.flatnonzero((Q > 0) & prior.any(axis=1))

    def build(th, vv):
        X = prior * np.exp(np.clip(th[:, None] * TLx[None, :], -60, 60)) * vv[None, :]
        rs = X.sum(axis=1)
        scale = np.where(rs > EPS, Q / np.maximum(rs, EPS), 0.0)
        return X * scale[:, None]

    err = np.inf
    for it in range(n_iter):
        # (a) per-row tilt: matches sum_j w_ij TL_j = TL_i - 1
        for i in rows_active:
            base = prior[i] * v
            tot0 = base.sum()
            if tot0 <= EPS:
                continue
            target = TL[i] - 1.0

            def mean_tl(th):
                w = base * np.exp(np.clip(th * TLx, -60, 60))
                s = w.sum()
                return (w * TLx).sum() / s if s > EPS else target

            lo, hi = -80.0, 80.0
            if mean_tl(lo) > target:
                theta[i] = lo
                continue
            if mean_tl(hi) < target:
                theta[i] = hi
                continue
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                if mean_tl(mid) < target:
                    lo = mid
                else:
                    hi = mid
            theta[i] = 0.5 * (lo + hi)

        # (b) column rescaling: matches sum_i F_ij = M2_j
        X = build(theta, v)
        cs = X.sum(axis=0)
        active = col_tgt > 0
        err = np.max(np.abs(cs[active] - col_tgt[active]) / col_tgt[active]) if active.any() else 0.0
        ratio = np.where(active & (cs > EPS), col_tgt / np.maximum(cs, EPS), 1.0)
        v = np.clip(v * ratio, 1e-30, 1e30)
        if err < tol:
            break

    X = build(theta, v)
    return X[:, :S], X[:, S], dict(iters=it + 1, col_err=err, theta=theta)


def reconstruct_flows(TL, B, Q, M2, sigma=0.6, diet_coverage=0.98,
                      n_iter=4000, tol=1e-12, verbose=False, noise=0.0, rng=None):
    """Reconstruct the flow matrix F_ij (prey j -> predator i).

    Parameters
    ----------
    sigma : width of the trophic-matching kernel. Small sigma = predators
            mostly eat exactly one level below them (more "chain-like"
            network), large sigma = wider omnivory.
    diet_coverage : for each predator, keep only the most important prey
            covering this fraction of its diet, then rerun IPF on that
            restricted support. Brings connectance down to a realistic
            value instead of the near-complete network raw maximum entropy
            gives.

    Returns (F, info) where info holds diagnostics and `slack` (the share of
    consumption attributed to detritus / to outside the model).
    """
    TL, B, Q, M2 = map(np.asarray, (TL, B, Q, M2))
    S = len(TL)
    M2 = M2.astype(float).copy()

    # Prey that nothing can be a predator of (typically the food web's top
    # predator, whose "mortality" is actually fishing): this flow cannot be
    # attributed to any predator, so it will end up in r_i instead.
    can_be_eaten = ((TL[:, None] > TL[None, :] + 1e-9) & (Q[:, None] > 0)).any(axis=0)
    M2_unassigned = np.where(can_be_eaten, 0.0, M2)
    M2 = np.where(can_be_eaten, M2, 0.0)

    tilt = None
    if noise > 0:
        rng = np.random.default_rng() if rng is None else rng
        tilt = np.exp(noise * rng.standard_normal((S, S + 1)))
    F, slack, diag = _ipf_with_tl(TL, B, Q, M2, None, sigma, n_iter, tol, tilt)

    # --- sparsification: diet coverage ---
    if diet_coverage is not None and diet_coverage < 1.0:
        support = np.zeros((S, S), bool)
        for i in range(S):
            row = F[i]
            if row.sum() <= EPS:
                continue
            order = np.argsort(-row)
            cum = np.cumsum(row[order]) / row.sum()
            k = int(np.searchsorted(cum, diet_coverage) + 1)
            support[i, order[:k]] = True
        for j in np.flatnonzero(M2 > 0):              # every prey keeps >= 1 predator
            if not support[:, j].any():
                support[np.argmax(F[:, j]), j] = True
        F, slack, diag = _ipf_with_tl(TL, B, Q, M2, support, sigma, n_iter, tol, tilt)

    DC = F / np.maximum(Q[:, None], _TINY)
    slack_frac = slack / np.maximum(Q, _TINY)
    TL_flow = np.where(Q > 0, 1.0 + DC @ TL + slack_frac * 1.0, 1.0)

    info = dict(slack=slack, slack_frac=slack_frac, TL_flow=TL_flow,
                M2_unassigned=M2_unassigned, col_err=diag["col_err"], iters=diag["iters"],
                row_err=float(np.max(np.abs(F.sum(axis=1) + slack - Q) / np.maximum(Q, _TINY))),
                tl_err=float(np.max(np.abs(TL_flow - TL))),
                n_links=int((F > 0).sum()), connectance=float((F > 0).sum() / S ** 2))
    if verbose:
        print(f"   IPF: {info['iters']} iterations, column error {info['col_err']:.1e}, "
              f"row error {info['row_err']:.1e}")
        print(f"   reconstructed trophic level: max deviation {info['tl_err']:.3f}")
        print(f"   links {info['n_links']}, connectance {info['connectance']:.3f}")
    return F, info


def flows_to_interactions(F, B, e):
    """Flow -> Lotka-Volterra interaction matrix conversion (Ecopath recipe).

        A_ij = + e_i F_ij / (B_i B_j)     predator i's gain from prey j
        A_ji = -     F_ij / (B_i B_j)     prey j's loss to predator i

    so that sum_j A_ij B_j = e_i Q_i^model / B_i (the "realised P/B") and
    sum_i A_ji B_i = -M2_j / B_j (the predation mortality rate).
    """
    F = np.asarray(F, float)
    denom = np.outer(B, B)
    gain = (e[:, None] * F) / denom
    loss = (F / denom).T
    A = gain - loss
    np.fill_diagonal(A, 0.0)
    return A


def build_model(A, B, alpha=1.0, C_floor_rel=1e-9):
    """Close the model: choose C_i and r_i so the equilibrium is exactly B.

    Recipe (the one behind the CSV's `C` / `r_alpha` columns, generalised to
    alpha):
        Int_i  = sum_{j != i} A_ij B_j          net interspecific effect
        C_i B_i = alpha * |Int_i|               self-regulation
        r_i     = C_i B_i - Int_i               so that r_i - C_i B_i + Int_i = 0

    alpha = 1 reproduces the file's own columns. Note that r_i = (alpha-1) *
    Int_i for a species with a net positive balance (a predator): at
    alpha = 1 its r is exactly ZERO, below that it is negative, above it is
    positive — which matters a great deal for the sensitivity index
    F_i = sum_j |V_ij r_j|.
    """
    Int = A @ B
    CB = alpha * np.abs(Int)
    floor = C_floor_rel * np.max(np.abs(Int)) if np.max(np.abs(Int)) > 0 else 0.0
    CB = np.maximum(CB, floor)
    C = CB / B
    r = CB - Int
    M = A - np.diag(C)
    return dict(Int=Int, C=C, r=r, M=M)


def load_ecosystem(path, alpha=1.0, sigma=0.6, diet_coverage=0.98,
                   drop_isolated=True, verbose=True, noise=0.0, rng=None):
    """Full chain CSV -> (species, TL, B, A, C, r, M).

    Returns a dict directly usable by the rest of the module.
    """
    d = read_ecopath_csv(path)
    TL, B, Q, e = d["TL"], d["B"], d["Q"], d["e"]

    F, info = reconstruct_flows(TL, B, Q, d["M2"], sigma=sigma,
                                diet_coverage=diet_coverage, verbose=False,
                                noise=noise, rng=rng)
    A = flows_to_interactions(F, B, e)

    keep = np.ones(len(TL), bool)
    if drop_isolated:
        keep = (np.abs(A).sum(axis=1) > 0) | (np.abs(A).sum(axis=0) > 0)
        if verbose and (~keep).any():
            print(f"   isolated species removed (no interaction): "
                  f"{[str(s) for s in d['species'][~keep]]}")

    idx = np.flatnonzero(keep)
    A = A[np.ix_(idx, idx)]
    F = F[np.ix_(idx, idx)]
    sub = {k: d[k][idx] for k in ("species", "TL", "B", "Q", "e", "Int", "gain", "M2")}
    mod = build_model(A, sub["B"], alpha=alpha)

    out = dict(path=str(path), alpha=alpha, sigma=sigma, S=len(idx), F=F, A=A,
               TL_flow=info["TL_flow"][idx], slack_frac=info["slack_frac"][idx],
               recon=info, kept=idx, Int_csv=sub["Int"])
    out.update(sub)
    out["Int"] = mod["Int"]          # interspecific effect recomputed from A
    out.update({k: mod[k] for k in ("C", "r", "M")})
    if verbose:
        print(f"   {out['S']} species, {int((F > 0).sum())} links, "
              f"connectance {(F > 0).sum() / out['S'] ** 2:.3f}, "
              f"max TL deviation {np.abs(out['TL_flow'] - out['TL']).max():.3f}")
    return out


# =====================================================================
# 2. ALGEBRA AND DYNAMICS
# =====================================================================

def compute_V(M):
    """V = -M^{-1}, i.e. V_ij = dN_i*/dr_j."""
    return -np.linalg.inv(M)


def equilibrium_and_stability(M, r):
    """Equilibrium N* = -M^{-1} r, feasibility, Jacobian and eigenvalues."""
    N = -np.linalg.solve(M, r)
    feasible = bool(np.all(N > 0))
    J = np.diag(N) @ M
    eig = np.linalg.eigvals(J)
    return dict(N=N, feasible=feasible, J=J, eigenvalues=eig,
                stable=bool(np.all(eig.real < 0)), max_real=float(eig.real.max()))


def relaxation_time(eigenvalues):
    """Relaxation time = 1 / |max Re(lambda)| (slowest mode)."""
    mr = np.max(np.asarray(eigenvalues).real)
    return float(np.inf) if mr >= 0 else float(1.0 / abs(mr))


def trophic_levels_flow(A, N):
    """T_i = 1 + sum_j w_ij T_j with w_ij = A_ij N_j / sum_k A_ik N_k (prey only)."""
    S = len(N)
    W = np.where(A > 0, A * N[None, :], 0.0)
    tot = W.sum(axis=1, keepdims=True)
    W = np.divide(W, tot, out=np.zeros_like(W), where=tot > _TINY)
    return np.linalg.solve(np.eye(S) - W, np.ones(S))


def simulate_dynamics(M, r, N0, t_end=200.0, n_points=500, extinction=0.0, rtol=1e-8, atol=1e-10):
    """Integrate dN/dt = N o (r + M N). Returns (t, N) with N of shape (S, n_points)."""
    def rhs(t, N):
        Np = np.maximum(N, 0.0)
        return Np * (r + M @ Np)

    t_eval = np.linspace(0.0, t_end, n_points)
    sol = solve_ivp(rhs, (0.0, t_end), np.asarray(N0, float), t_eval=t_eval,
                    method="LSODA", rtol=rtol, atol=atol)
    N = sol.y
    if extinction > 0:
        N = np.where(N < extinction, 0.0, N)
    return sol.t, N


def removal_equilibrium(M, r, exclude=(), tol=0.0, max_iter=None):
    """Equilibrium after removing species, via iterative removal assembly.

    Solves N* = -M^{-1} r on the survivors; any species with predicted
    abundance <= tol is removed in turn, and the process repeats.

    Returns (N_full (0 for absent species), list of survivor indices, status).
    """
    S = M.shape[0]
    alive = np.ones(S, bool)
    alive[list(exclude)] = False
    max_iter = max_iter or S + 2
    status = "ok"
    for _ in range(max_iter):
        idx = np.flatnonzero(alive)
        if idx.size == 0:
            status = "total extinction"
            break
        sub = M[np.ix_(idx, idx)]
        try:
            Nsub = -np.linalg.solve(sub, r[idx])
        except np.linalg.LinAlgError:
            status = "singular"
            break
        bad = Nsub <= tol
        if not bad.any():
            break
        alive[idx[bad]] = False
    else:
        status = "did not converge"
    N = np.zeros(S)
    idx = np.flatnonzero(alive)
    if idx.size:
        try:
            N[idx] = -np.linalg.solve(M[np.ix_(idx, idx)], r[idx])
        except np.linalg.LinAlgError:
            status = "singular"
    return N, list(idx), status


def simulate_removal_dynamics(M, r, N0, removed, t_end=500.0, n_points=400,
                              extinction_rel=1e-6):
    """Dynamics of the REDUCED system after removing one (or more) species.

    The removed species is taken out of the system entirely, not just set to
    zero: otherwise a solver can let it numerically "regrow" over a long
    horizon.

    Returns (t, N_traj (n_survivors, n_points), idx (original indices),
    extinct_idx (original indices that went extinct during the dynamics)).
    """
    S = M.shape[0]
    removed = list(np.atleast_1d(removed))
    idx = np.array([i for i in range(S) if i not in removed])
    Ms, rs, N0s = M[np.ix_(idx, idx)], r[idx], np.asarray(N0, float)[idx]
    t, N = simulate_dynamics(Ms, rs, N0s, t_end=t_end, n_points=n_points)
    threshold = extinction_rel * np.maximum(N0s, _TINY)
    extinct = np.flatnonzero(N[:, -1] < threshold)
    return t, N, list(idx), [int(idx[k]) for k in extinct]


# =====================================================================
# 3. CONTROL INDICES
# =====================================================================

def lambda_direct_matrix(A, C):
    """lambda^direct_ij = |A_ij A_ji| / (C_i C_j): strength of the direct
    feedback loop between i and j, relative to their self-regulation."""
    L = np.abs(A * A.T) / np.outer(C, C)
    np.fill_diagonal(L, 0.0)
    return L


def lambda_realized_matrix(V):
    """lambda^realised_ij = |V_ij V_ji| / |V_ii V_jj|: same idea, but on the
    full response (all indirect loops included)."""
    d = np.abs(np.diag(V))
    L = np.abs(V * V.T) / np.outer(d, d)
    np.fill_diagonal(L, 0.0)
    return L


def self_control(C, V):
    """s_i = log(C_i V_ii).

    V_ii is i's response to a perturbation of its own r_i, within the
    network. In isolation, the species would respond with 1/C_i. So
    C_i V_ii is the ratio "response in the network / response in isolation":
        s_i < 0 : the network DAMPS i's response  (self-control reinforced)
        s_i = 0 : i responds as if it were alone  (pure self-control)
        s_i > 0 : the network AMPLIFIES i's response (mutual control)
    """
    return np.log(np.abs(np.asarray(C) * np.diag(V)))


def Lambda_global(C, V):
    """Global index: (|Lambda| = <|s_i|>, signed Lambda = <s_i>)."""
    s = self_control(C, V)
    return float(np.mean(np.abs(s))), float(np.mean(s))


def sensitivity_flux_matrix(V, r):
    """Matrix of contributions |V_ij r_j|.

    This is, term by term, the decomposition of the equilibrium abundance
        N_i = sum_j V_ij r_j
    so |V_ij r_j| measures "how much of i's abundance rests on species j"
    (and, to first order, by how much N_i would move if j were removed).
    """
    return np.abs(np.asarray(V) * np.asarray(r)[None, :])


def sensitivity_flux(V, r, include_self=True):
    """F_i = sum_j |V_ij r_j|  (corrected version of the older F_i = sum_j |V_ij|).

    include_self=False excludes the j = i term.
    """
    W = sensitivity_flux_matrix(V, r)
    if not include_self:
        W = W.copy()
        np.fill_diagonal(W, 0.0)
    return W.sum(axis=1)


def control_decomposition(V, TL, r=None, width=0.5, exclude_self=True):
    """Splits each species' sensitivity by the trophic origin of the source.

    Weight w_ij = |V_ij r_j| if r is provided (corrected definition), |V_ij|
    otherwise (older definition). Categories: j above i (TL_j - TL_i >
    width), below (< -width), or at the same level (otherwise).

    Returns a dict with above / below / same (fractions), F (total) and,
    if exclude_self=False, the share self = |V_ii r_i| / F_i.
    """
    V = np.asarray(V)
    S = V.shape[0]
    W = sensitivity_flux_matrix(V, r) if r is not None else np.abs(V)
    self_w = np.diag(W).copy()
    if exclude_self:
        W = W.copy()
        np.fill_diagonal(W, 0.0)
    tot = W.sum(axis=1)
    dTL = TL[None, :] - TL[:, None]
    above = dTL > width
    below = dTL < -width
    same = ~above & ~below
    if exclude_self:
        np.fill_diagonal(same, False)
    with np.errstate(invalid="ignore", divide="ignore"):
        f = lambda mask: np.where(tot > _TINY, (W * mask).sum(axis=1) / np.maximum(tot, _TINY), np.nan)
        out = dict(above=f(above), below=f(below), same=f(same), F=tot,
                   self_share=np.where(tot + self_w > _TINY, self_w / (tot + self_w), np.nan))
    return out


# =====================================================================
# 4. ENSEMBLE: what inferring A actually leaves undetermined
# =====================================================================

def ensemble_indices(path, n=30, alpha=1.0, sigma=0.6, diet_coverage=0.90,
                     noise=0.8, seed=0, extra=None):
    """Draw `n` different A matrices, ALL compatible with the same data.

    Each draw satisfies exactly the same constraints (biomasses, total
    consumption, predation mortalities, trophic levels): only how the flows
    are split between partners changes. The spread of indices over this
    ensemble therefore measures precisely the uncertainty coming from the
    fact that matrix A is not directly observed.

    Returns a DataFrame (one row per draw).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n):
        d = load_ecosystem(path, alpha=alpha, sigma=sigma, diet_coverage=diet_coverage,
                           verbose=False, noise=(0.0 if k == 0 else noise), rng=rng)
        V = compute_V(d["M"])
        eq = equilibrium_and_stability(d["M"], d["r"])
        abs_lambda, signed_lambda = Lambda_global(d["C"], V)
        dec = control_decomposition(V, d["TL"], r=d["r"])
        realized_lambda = lambda_realized_matrix(V)
        rows.append(dict(draw=k, S=d["S"], links=int((d["A"] > 0).sum()),
                         connectance=float((d["A"] > 0).sum() / d["S"] ** 2),
                         stable=eq["stable"], maxRe=eq["max_real"],
                         tau=relaxation_time(eq["eigenvalues"]),
                         Lambda_signed=signed_lambda, Lambda_abs=abs_lambda,
                         above=float(np.nanmean(dec["above"])),
                         below=float(np.nanmean(dec["below"])),
                         same=float(np.nanmean(dec["same"])),
                         pct_pairs_above1=100 * float((realized_lambda[realized_lambda > 1e-12] > 1).mean()),
                         s=self_control(d["C"], V), species=d["species"]))
        if extra is not None:
            rows[-1].update(extra(d, V))
    return pd.DataFrame(rows)


# =====================================================================
# 5. READING THE ECOBASE EXTRACTION FORMAT
# =====================================================================
# Produced by `ecobase_extraction.py`: one CSV per species (data/ecosystems/
# <slug>_<model_number>.csv) plus its alpha_ij interaction matrix
# (data/alpha/alpha_<slug>_<model_number>.csv).
# =====================================================================

def load_ecobase(csv_path, alpha_path, alpha_self=0.7, drop_detritus=True,
                 r_mode="alpha", verbose=False):
    """Load an ecosystem extracted from EcoBase: per-species CSV + alpha matrix.

    Unlike `load_ecosystem`, NO reconstruction is needed here: the
    interaction matrix comes directly from Ecopath's own diet matrices.

    Parameters
    ----------
    csv_path   : ecosystems/<slug>_<model_number>.csv
                 (as written by ecobase_extraction.py's ECO_DIR)
    alpha_path : alpha/alpha_<slug>_<model_number>.csv
                 (index and columns are group_seq, as written by ALPHA_DIR)
    alpha_self : self-regulation recipe, C_i B_i = alpha_self * |Int_i|
    drop_detritus : remove detritus compartments, which are not species
                 (their biomass does not grow multiplicatively)
    r_mode     : "alpha"  -> r_i = C_i B_i - Int_i, equilibrium exactly at B
                 "physio" -> r_i = the r_physio column; the equilibrium is
                             then NOT at B (the residual equals fishing
                             mortality)

    Returns a dict in the same format as `load_ecosystem`.
    """
    df = pd.read_csv(csv_path)
    A = pd.read_csv(alpha_path, index_col=0)
    A.columns = A.columns.astype(str)
    A.index = A.index.astype(str)
    seq = df["group_seq"].astype(str).to_numpy()
    missing_seq = [s for s in seq if s not in A.index or s not in A.columns]
    if missing_seq:
        raise ValueError(f"group_seq missing from the alpha matrix: {missing_seq[:5]}")
    A = A.loc[seq, seq].to_numpy(float)
    np.fill_diagonal(A, 0.0)              # cannibalism is tracked separately

    keep = np.ones(len(df), bool)
    if drop_detritus and "is_detritus" in df:
        keep &= ~df["is_detritus"].to_numpy(bool)
    keep &= np.isfinite(df["Biomass"].to_numpy(float)) & (df["Biomass"].to_numpy(float) > 0)
    keep &= np.isfinite(df["TL"].to_numpy(float))
    # Isolated species: an all-zero row and column would make M singular.
    idx = np.flatnonzero(keep)
    A_sub = A[np.ix_(idx, idx)]
    connected = (np.abs(A_sub).sum(axis=0) + np.abs(A_sub).sum(axis=1)) > 0
    idx = idx[connected]

    A = A[np.ix_(idx, idx)]
    sub = df.iloc[idx].reset_index(drop=True)
    B = sub["Biomass"].to_numpy(float)
    mod = build_model(A, B, alpha=alpha_self)

    r = mod["r"] if r_mode == "alpha" else sub["r_physio"].to_numpy(float)
    M = A - np.diag(mod["C"])

    out = dict(path=str(csv_path), alpha=alpha_self, S=len(idx), A=A, M=M,
               C=mod["C"], r=r, Int=mod["Int"], kept=idx, r_mode=r_mode,
               species=sub["Species"].to_numpy(), TL=sub["TL"].to_numpy(float),
               B=B, e=np.nan_to_num(sub["e"].to_numpy(float)),
               Q=sub["Q"].to_numpy(float),
               ecosystem=str(sub["ecosystem"].iloc[0]) if "ecosystem" in sub else "",
               n_removed=int(len(df) - len(idx)))
    if verbose:
        eq = equilibrium_and_stability(M, r)
        print(f"   {out['S']} species ({out['n_removed']} removed), "
              f"{int((A > 0).sum())} links, connectance {(A > 0).sum() / out['S'] ** 2:.3f}, "
              f"feasible {eq['feasible']}, stable {eq['stable']}")
    return out
