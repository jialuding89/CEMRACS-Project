"""
analyse_lot.py -- batch analysis of the ecosystems extracted from EcoBase.

Walks the extraction folders produced by `ecobase_extraction.py`, computes
each ecosystem's descriptive and dynamical metrics, and writes ONE summary
file (one row per ecosystem) that stays a few tens of kilobytes.

Usage:
    python analyse_lot.py --eco-dir data/ecosystems --alpha-dir data/alpha

Useful options:
    --alpha-self 0.7         self-regulation recipe C_i B_i = a |Int_i|
    --alpha-list 0.3,0.7,1.5   several values: one row per (ecosystem, alpha)
    --stability-threshold    compute alpha*, the smallest alpha that makes
                             the equilibrium stable (bisection, ~25 solves)
    --species FILE           also write a per-species table (much larger)
    --out FILE               default: ecosystems_summary.csv
    --index FILE             CSV of the models to keep (defaults to
                             ecobase_extraction's index_ecosystems.csv,
                             "file" column) -- useful since the eco/alpha
                             folders may still contain rejected models

Dependencies: numpy, pandas, scipy, and foodweb_ecopath.py in the same folder.
"""

import argparse
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from ecobase_extraction import ECO_DIR, ALPHA_DIR, OUT_DIR
from foodweb_ecopath import (
    load_ecobase, compute_V, equilibrium_and_stability, relaxation_time,
    trophic_levels_flow, self_control, control_decomposition,
    sensitivity_flux_matrix,
)


# ---------------------------------------------------------------------------
# Descriptive metrics: structural, computed from topology alone
# ---------------------------------------------------------------------------

def topological_trophic_level(link):
    """Topological T (uniform weights on prey), and the spectral radius.

    T = 1 + W T only has a finite solution if rho(W) < 1, i.e. if the link
    graph is acyclic. Because alpha matrices are SUMS of gains and losses, a
    mutually-predating pair can produce a sign cycle: this is detected
    instead of silently returning a meaningless solution.
    """
    n = len(link)
    W = link.astype(float)
    s = W.sum(axis=1, keepdims=True)
    W = np.divide(W, s, out=np.zeros_like(W), where=s > 0)
    rho = float(np.abs(np.linalg.eigvals(W)).max()) if n else 0.0
    if rho >= 1 - 1e-9:
        return np.full(n, np.nan), rho
    return np.linalg.solve(np.eye(n) - W, np.ones(n)), rho


def topological_omnivory(link, T):
    """Variance of prey trophic levels, uniform weights."""
    out = np.full(len(link), np.nan)
    if not np.all(np.isfinite(T)):
        return out, np.zeros(len(link), bool)
    consumers = link.sum(axis=1) > 0
    for i in np.flatnonzero(consumers):
        prey = np.flatnonzero(link[i])
        out[i] = float(np.mean((T[prey] - (T[i] - 1.0)) ** 2))
    return out, consumers


def flow_omnivory(A, N, T):
    """Ecopath's own omnivory index: weighted by flow."""
    W = np.where(A > 0, A * N[None, :], 0.0)
    tot = W.sum(axis=1, keepdims=True)
    w = np.divide(W, tot, out=np.zeros_like(W), where=tot > 0)
    return (w * (T[None, :] - (T[:, None] - 1.0)) ** 2).sum(axis=1), tot.ravel() > 0


# ---------------------------------------------------------------------------
# Stability threshold
# ---------------------------------------------------------------------------

def stability_threshold(csv, alpha_csv, lo=0.02, hi=50.0, n_iter=22, **kw):
    """Smallest alpha making the equilibrium stable, by bisection.

    Self-regulation being stabilising, "stable" is monotone increasing in
    alpha, so bisection is valid here. Returns NaN if never stable.
    """
    def stable(a):
        try:
            d = load_ecobase(csv, alpha_csv, alpha_self=a, **kw)
            return equilibrium_and_stability(d["M"], d["r"])["stable"]
        except Exception:
            return False

    if not stable(hi):
        return np.nan
    if stable(lo):
        return lo
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        if stable(mid):
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# Consistency checks on the alpha matrix
# ---------------------------------------------------------------------------

def check_interspecific_balance(csv, alpha_csv):
    """Checks sum_j alpha_ij B_j = the Interspecific_effect column.

    Done on the FULL matrix, before any species is dropped: the file's
    column includes the detritus contribution, which the analysis later
    discards.
    """
    d = pd.read_csv(csv)
    if "Interspecific_effect" not in d.columns:
        return np.nan
    A = pd.read_csv(alpha_csv, index_col=0)
    A.index = A.index.astype(str)
    A.columns = A.columns.astype(str)
    seq = d["group_seq"].astype(str)
    if not (seq.isin(A.index).all() and seq.isin(A.columns).all()):
        return np.nan
    M = A.loc[seq, seq].to_numpy(float)
    np.fill_diagonal(M, 0.0)
    B = d["Biomass"].to_numpy(float)
    return float(np.nanmax(np.abs(np.nan_to_num(M @ np.nan_to_num(B))
                                  - d["Interspecific_effect"].to_numpy(float))))


def consistency_checks(A, B, file_interspecific_effect=None):
    """Invariants that must hold regardless of the parameterisation used.

    Predation destroys biomass overall, so for every pair
        B_i (a_ij B_j) + B_j (a_ji B_i) = -(1-e_i) G_ij - (1-e_j) G_ji <= 0
    i.e. a_ij + a_ji <= 0. This is the only valid sign test: the ratio
    |a_ji / a_ij| = e does NOT hold when two groups eat each other, in which
    case a_ij mixes a gain and a loss.
    """
    Ao = A.copy()
    np.fill_diagonal(Ao, 0.0)
    iu = np.triu_indices(len(Ao), 1)
    pair_sum = (Ao + Ao.T)[iu]
    scale = np.abs(Ao[iu]) + np.abs(Ao.T[iu])
    active = scale > 0
    rel = np.zeros_like(pair_sum)
    rel[active] = pair_sum[active] / scale[active]
    out = dict(n_pairs=int(active.sum()),
               sign_violations=int((rel > 1e-9).sum()),
               worst_violation=float(rel.max()) if len(rel) else 0.0)
    if file_interspecific_effect is not None:
        out["interspecific_effect_error"] = float(
            np.nanmax(np.abs(Ao @ B - file_interspecific_effect))
        )
    return out


# ---------------------------------------------------------------------------
# Processing a single ecosystem
# ---------------------------------------------------------------------------

def analyze_ecosystem(csv, alpha_csv, alpha_self, threshold=False, r_mode="alpha",
                      drop_detritus=True, same_level_width=0.5):
    d = load_ecobase(csv, alpha_csv, alpha_self=alpha_self, r_mode=r_mode,
                     drop_detritus=drop_detritus)
    A, B, C, r, M, S = d["A"], d["B"], d["C"], d["r"], d["M"], d["S"]

    checks = consistency_checks(A, B)
    checks["interspecific_effect_error"] = check_interspecific_balance(csv, alpha_csv)  # on the full matrix

    eq = equilibrium_and_stability(M, r)
    V = compute_V(M)
    s = self_control(C, V)
    T = trophic_levels_flow(A, B)

    link = A > 0
    T_topo, rho_topo = topological_trophic_level(link)
    oi_topo, cons_topo = topological_omnivory(link, T_topo)
    oi_flow, cons_flow = flow_omnivory(A, B, T)

    dec = control_decomposition(V, T, r=r, width=same_level_width, exclude_self=True)
    dec_self = control_decomposition(V, T, r=r, width=same_level_width, exclude_self=False)

    L = int(link.sum())
    row = dict(
        file=Path(csv).name,
        ecosystem=d.get("ecosystem", ""),
        alpha_self=alpha_self,
        r_mode=r_mode,
        # --- descriptive (structural) ---
        S=S,
        n_removed=d["n_removed"],
        links=L,
        connectance=L / S ** 2 if S else np.nan,
        max_T_topo=float(np.nanmax(T_topo)) if np.isfinite(T_topo).any() else np.nan,
        rho_topo=rho_topo,
        acyclic=bool(rho_topo < 1 - 1e-9),
        OI_topo=float(np.nanmedian(oi_topo[cons_topo])) if cons_topo.any() else np.nan,
        max_T_flow=float(np.nanmax(T)),
        OI_flow=float(np.nanmedian(oi_flow[cons_flow])) if cons_flow.any() else np.nan,
        n_basal=int((T < 1.01).sum()),
        frac_basal=float((T < 1.01).mean()),
        total_B=float(B.sum()),
        logB_T_slope=float(np.polyfit(T, np.log10(B), 1)[0]),
        # --- dynamical ---
        feasible=bool(eq["feasible"]),
        exact_equilibrium=bool(np.allclose(eq["N"], B, rtol=1e-6)),
        stable=bool(eq["stable"]),
        max_Re_lambda=float(eq["max_real"]),
        tau=float(relaxation_time(eq["eigenvalues"])),
        S_global=float(np.mean(s)),
        S_abs=float(np.mean(np.abs(s))),
        s_min=float(s.min()), s_med=float(np.median(s)), s_max=float(s.max()),
        s_sd=float(s.std()),
        V_ii_negative=int((np.diag(V) < 0).sum()),
        F_bottom=float(np.nanmean(dec["below"])),
        F_same=float(np.nanmean(dec["same"])),
        F_top=float(np.nanmean(dec["above"])),
        # biomass-weighted: gives more weight to the dominant groups
        F_bottom_wB=float(np.average(np.nan_to_num(dec["below"]), weights=B)),
        F_same_wB=float(np.average(np.nan_to_num(dec["same"]), weights=B)),
        F_top_wB=float(np.average(np.nan_to_num(dec["above"]), weights=B)),
        pi_self=float(np.nanmean(dec_self["self_share"])),
        corr_T_Fbottom=float(np.corrcoef(T, np.nan_to_num(dec["below"]))[0, 1]),
        corr_T_Ftop=float(np.corrcoef(T, np.nan_to_num(dec["above"]))[0, 1]),
        corr_T_s=float(np.corrcoef(T, s)[0, 1]),
        # --- consistency checks ---
        **checks,
    )
    if threshold:
        row["alpha_threshold"] = stability_threshold(csv, alpha_csv, r_mode=r_mode,
                                                      drop_detritus=drop_detritus)

    per_species = pd.DataFrame(dict(
        file=Path(csv).name, ecosystem=row["ecosystem"], alpha_self=alpha_self,
        Species=d["species"], TL=d["TL"], T_flow=T, T_topo=T_topo, B=B,
        C=C, r=r, Int=d["Int"], s=s, V_ii=np.diag(V),
        F_i=sensitivity_flux_matrix(V, r).sum(axis=1),
        F_bottom=dec["below"], F_same=dec["same"], F_top=dec["above"],
        pi_self=dec_self["self_share"], OI_topo=oi_topo, OI_flow=oi_flow,
        n_prey=link.sum(axis=1), n_predators=link.sum(axis=0),
    ))
    return row, per_species


# ---------------------------------------------------------------------------

def pair_ecosystem_files(eco_dir, alpha_dir):
    """Pairs each ecosystem CSV with its alpha matrix CSV."""
    eco_dir, alpha_dir = Path(eco_dir), Path(alpha_dir)
    pairs = []
    for csv in sorted(eco_dir.glob("*.csv")):
        candidate = alpha_dir / f"alpha_{csv.name}"
        if not candidate.exists():                      # tolerate a different naming
            alternatives = list(alpha_dir.glob(f"*{csv.stem}*.csv"))
            candidate = alternatives[0] if alternatives else None
        pairs.append((csv, candidate))
    return pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eco-dir", default=str(ECO_DIR))
    ap.add_argument("--alpha-dir", default=str(ALPHA_DIR))
    ap.add_argument("--out", default="ecosystems_summary.csv")
    ap.add_argument("--species", default=None,
                    help="optional file for the per-species table")
    ap.add_argument("--alpha-self", type=float, default=0.7)
    ap.add_argument("--alpha-list", default=None,
                    help="e.g. 0.3,0.7,1.5 -- one row per (ecosystem, alpha)")
    ap.add_argument("--r-mode", default="alpha", choices=["alpha", "physio"])
    ap.add_argument("--keep-detritus", action="store_true")
    ap.add_argument("--stability-threshold", action="store_true")
    ap.add_argument("--index", default=str(OUT_DIR / "index_ecosystems.csv"),
                    help="CSV listing the files to keep (column 'file'), as "
                         "written by ecobase_extraction.py. Useful since the "
                         "eco/alpha folders may still contain rejected models. "
                         "Pass an empty string to disable filtering.")
    args = ap.parse_args()

    alphas = [float(x) for x in args.alpha_list.split(",")] if args.alpha_list \
        else [args.alpha_self]

    pairs = pair_ecosystem_files(args.eco_dir, args.alpha_dir)
    if args.index:
        index_path = Path(args.index)
        if index_path.exists():
            keep_set = set(pd.read_csv(index_path)["file"])
            before = len(pairs)
            pairs = [(c, a) for c, a in pairs if c.name in keep_set]
            print(f"index: {len(pairs)}/{before} files kept")
        else:
            print(f"index file not found ({index_path}): keeping every CSV in --eco-dir")
    if not pairs:
        sys.exit(f"No CSV in {args.eco_dir}")
    print(f"{len(pairs)} ecosystems found, {sum(a is not None for _, a in pairs)} "
          f"with an alpha matrix")

    rows, tables, failures = [], [], []
    for k, (csv, acsv) in enumerate(pairs, 1):
        if acsv is None:
            failures.append(dict(file=csv.name, error="missing alpha matrix"))
            print(f"[{k}/{len(pairs)}] {csv.name}: no alpha matrix")
            continue
        for a in alphas:
            try:
                row, species = analyze_ecosystem(
                    csv, acsv, alpha_self=a,
                    threshold=(args.stability_threshold and a == alphas[0]),
                    r_mode=args.r_mode, drop_detritus=not args.keep_detritus)
            except Exception as exc:
                failures.append(dict(file=csv.name, alpha=a,
                                     error=f"{type(exc).__name__}: {exc}"[:200]))
                print(f"[{k}/{len(pairs)}] {csv.name} (a={a}): FAILED "
                      f"{type(exc).__name__}")
                if len(failures) <= 3:
                    traceback.print_exc(limit=2)
                continue
            rows.append(row)
            if args.species:
                tables.append(species)
        if rows:
            d = rows[-1]
            flag = ""
            if d["sign_violations"]:
                flag += f" [sign:{d['sign_violations']}]"
            if not d["exact_equilibrium"]:
                flag += " [equilibrium!]"
            if not d["stable"]:
                flag += " [unstable]"
            print(f"[{k}/{len(pairs)}] {csv.name}: S={d['S']}, "
                  f"maxT={d['max_T_topo']:.2f}, OI={d['OI_topo']:.3f}, "
                  f"<s>={d['S_global']:+.3f}, Fb={d['F_bottom']:.2f}{flag}")

    if not rows:
        sys.exit("No ecosystem analysed.")

    summary = pd.DataFrame(rows)
    summary.to_csv(args.out, index=False)
    print(f"\n{len(summary)} rows -> {Path(args.out).resolve()}")
    if args.species and tables:
        pd.concat(tables, ignore_index=True).to_csv(args.species, index=False)
        print(f"per-species table -> {Path(args.species).resolve()}")
    if failures:
        pd.DataFrame(failures).to_csv("analyse_lot_failures.csv", index=False)
        print(f"{len(failures)} failures -> analyse_lot_failures.csv")

    # ------------------------------------------------------------------
    print("\n===== CONSISTENCY CHECKS =====")
    print(f"sign violations (should be 0): {int(summary['sign_violations'].sum())}")
    if "interspecific_effect_error" in summary:
        print(f"max error on Int (should be ~1e-13): "
              f"{summary['interspecific_effect_error'].max():.1e}")
    print(f"exact equilibrium at B: {int(summary['exact_equilibrium'].sum())}/{len(summary)}")
    print(f"V_ii < 0 (s_i loses its meaning): "
          f"{int((summary['V_ii_negative'] > 0).sum())} rows out of {len(summary)}")
    if "acyclic" in summary:
        print(f"cyclic sign graph (topological T undefined): "
              f"{int((~summary['acyclic']).sum())} rows")

    print("\n===== STABILITY =====")
    for a in alphas:
        sub = summary[summary["alpha_self"] == a]
        print(f"  alpha = {a:<5} : {int(sub['stable'].sum())}/{len(sub)} stable")
    if args.stability_threshold and "alpha_threshold" in summary:
        # alpha_threshold is only computed for the first alpha in the list
        base = summary[summary["alpha_self"] == alphas[0]]
        thr = base["alpha_threshold"].dropna()
        print(f"  alpha*: median {thr.median():.2f}, "
              f"range [{thr.min():.2f}, {thr.max():.2f}], "
              f"never stable: {int(base['alpha_threshold'].isna().sum())}/{len(base)}")
        print(f"  -> no single alpha stabilises the whole batch below "
              f"{thr.max():.2f}")

    print("\n===== METRICS (reference alpha) =====")
    ref = summary[summary["alpha_self"] == alphas[0]]
    cols = ["S", "connectance", "max_T_topo", "OI_topo", "S_global",
            "F_bottom", "F_same", "F_top"]
    print(ref[cols].describe().loc[["mean", "std", "min", "50%", "max"]].round(3).to_string())

    print("\n===== CORRELATIONS descriptive -> dynamical =====")
    descriptive = ["S", "max_T_topo", "OI_topo", "connectance", "frac_basal"]
    dynamical = ["S_global", "F_bottom", "F_same", "F_top"]
    ok = ref["stable"] & (ref["V_ii_negative"] == 0)
    print(f"(over {int(ok.sum())} stable ecosystems)")
    print(ref.loc[ok, descriptive + dynamical].corr().loc[descriptive, dynamical].round(3).to_string())


if __name__ == "__main__":
    main()
