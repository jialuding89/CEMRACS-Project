"""
Fonctions "coeur" pour l'analyse du réseau trophique paramétré à partir
d'un modèle Ecopath (fichier resultats_cemracs.xlsx).

Modèle (identique à reseau_50_especes.ipynb) :

    dN_i/dt = N_i * ( r_i - C_i N_i + sum_{j != i} A_ij N_j )

M = A avec diagonale -C_i ;  N* = -M^-1 r ;  V = -M^-1 = dN*/dr
"""
import numpy as np
from scipy.integrate import solve_ivp


def load_ecopath_parameters(xlsx_path, alpha="1"):
    """Charge especes, biomasses, A_full (hors diagonale) et construit
    M (diagonale = C_alpha), r (= r_alpha) pour le scenario alpha choisi
    (l'un de '0.1', '1', '10' dans le classeur fourni).

    Renvoie un dict avec : species, B (biomasse observee), A (interactions,
    diagonale mise a zero), C (auto-regulation, positive), r, M, TL (niveau
    trophique Ecopath), Biomass sheet complet.
    """
    import pandas as pd

    ps = pd.read_excel(xlsx_path, sheet_name="parameter_summary")
    A_df = pd.read_excel(xlsx_path, sheet_name="A_full", index_col=0)
    eco = pd.read_excel(xlsx_path, sheet_name="ecopath")

    species = ps["Species"].tolist()
    assert A_df.index.tolist() == species and A_df.columns.tolist() == species

    B = ps["Biomass"].to_numpy(float)
    A_raw = A_df.to_numpy(float)          # matrice complete, diagonale = terme intraspecifique brut Ecopath
    A = A_raw.copy()
    np.fill_diagonal(A, 0.0)              # on isole l'auto-regulation dans C, comme dans le modele

    C_diag = ps[f"C_alpha_{alpha}"].to_numpy(float)   # deja = M_ii (negatif)
    r = ps[f"r_alpha_{alpha}"].to_numpy(float)
    C = -C_diag                                        # auto-regulation positive C_i

    M = A.copy()
    np.fill_diagonal(M, C_diag)

    TL = eco.set_index("Species").loc[species, "TL"].to_numpy(float)

    return dict(species=species, B=B, A=A, C=C, r=r, M=M, TL=TL,
                parameter_summary=ps, ecopath=eco, A_full_raw=A_raw)


def compute_V(M):
    """V = -M^-1, V_ij = dN_i*/dr_j."""
    return -np.linalg.inv(M)


def equilibrium_and_stability(M, r):
    N = -np.linalg.solve(M, r)
    feasible = bool(np.all(N > 0))
    return dict(N=N, feasible=feasible)


def relaxation_time(eigenvalues):
    """tau = 1 / min|Re(lambda)| : temps du mode le plus lent."""
    re = np.abs(eigenvalues.real)
    re = re[re > 0]
    return 1.0 / re.min() if len(re) else np.inf


def simulate_dynamics(M, r, N0, t_end, n_points=800, rtol=1e-9, atol=1e-12):
    def rhs(t, N):
        return N * (r + M @ N)

    t_eval = np.linspace(0, t_end, n_points)
    sol = solve_ivp(rhs, (0, t_end), N0, t_eval=t_eval, method="LSODA",
                     rtol=rtol, atol=atol)
    return sol.t, sol.y


def lambda_direct_matrix(A, C):
    """lambda_ij^direct = |A_ij A_ji| / (C_i C_j)."""
    S = len(C)
    num = np.abs(A * A.T)
    den = np.outer(C, C)
    with np.errstate(divide="ignore", invalid="ignore"):
        L = num / den
    np.fill_diagonal(L, np.nan)
    return L


def lambda_realized_matrix(V):
    """lambda_ij^realise = |V_ij V_ji| / |V_ii V_jj|."""
    num = np.abs(V * V.T)
    diagV = np.diag(V)
    den = np.abs(np.outer(diagV, diagV))
    with np.errstate(divide="ignore", invalid="ignore"):
        L = num / den
    np.fill_diagonal(L, np.nan)
    return L


def self_control(C, V):
    """s_i = log(C_i * V_ii).
    Peut renvoyer NaN si C_i * V_ii <= 0 (typiquement proche ou au-dela d'une
    perte de stabilite, ou V_ii change de signe) : c'est une information en
    soi, pas une erreur a masquer."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log(C * np.diag(V))


def Lambda_global(C, V):
    s = self_control(C, V)
    return np.mean(np.abs(s)), np.mean(s)


def trophic_levels_flow(A, N, eps=1e-12):
    """Niveau trophique pondere par les flux realises (comme dans le
    notebook a 50 especes) : T_i = 1 + sum_j w_ij T_j, avec
    w_ij = A_ij N_j / sum_k A_ik N_k, la somme portant sur les proies de i
    (A_ij > 0)."""
    S = A.shape[0]
    pos = np.where(A > 0, A * N[np.newaxis, :], 0.0)
    row_sum = pos.sum(axis=1)
    W = np.zeros_like(A)
    has_prey = row_sum > eps
    W[has_prey] = pos[has_prey] / row_sum[has_prey, None]
    Tvec = np.linalg.solve(np.eye(S) - W, np.ones(S))
    return Tvec
