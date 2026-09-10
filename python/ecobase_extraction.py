"""
ecobase_extraction.py
======================

Extract Ecopath food-web models from EcoBase for all marine ecosystems.

Two ways to use it
-------------------
- `main()` runs the full pipeline: for every marine model in EcoBase it
  builds a per-group species table and an interaction matrix, applies
  quality filters, and writes one CSV per retained ecosystem plus a few
  summary/audit CSVs (see OUTPUT below).
- `model_indicators(model_number)` is a lighter-weight alternative that
  returns a single summary row (group/taxa counts, trophic levels,
  omnivory) for one model, without building the full interaction matrix.
  Useful for a quick survey before running the full extraction.

Output (written under OUT_DIR)
-------------------------------
    ecosystems/<slug>_<model_number>.csv   one row per functional group
    alpha/alpha_<slug>_<model_number>.csv  the alpha_ij interaction matrix
    index_ecosystems.csv        one row per retained model
    ecobase_species_all.csv     concatenation of all retained models
    ecobase_species_rejected.csv models dropped by the quality filters, with reason
    ecobase_species_failed.csv  models that raised an error while parsing
    extraction_audit.csv        consistency checks, one row per model

Dependencies: requests, pandas, numpy

Proxy: by default this connects DIRECTLY to EcoBase (for use outside the
institute's network). From the internal network, run instead:
    ECOBASE_PROXY=1 python ecobase_extraction.py
"""

from __future__ import annotations

import os
import re
import time
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# =====================================================================================
# 1. CONFIGURATION
# =====================================================================================

BASE_URL = "https://sirs.agrocampus-ouest.fr/EcoBase/php/webser"

# Internal Ifremer/Agrocampus proxy: unreachable from outside that network.
INTERNAL_PROXY = "http://134.246.166.26:3128"
USE_PROXY = bool(os.environ.get("ECOBASE_PROXY"))
PROXIES = {"http": INTERNAL_PROXY, "https": INTERNAL_PROXY} if USE_PROXY else None

# verify=False was only needed to work around a certificate issue behind the
# proxy. Set to False if you hit an SSL error on a direct connection too.
VERIFY_SSL = not USE_PROXY
TIMEOUT = 20

# trust_env=False stops requests from picking up stray HTTP_PROXY /
# HTTPS_PROXY environment variables.
SESSION = requests.Session()
SESSION.trust_env = USE_PROXY

CACHE_DIR = Path("cache_ecobase")   # raw XML, so models aren't re-downloaded every run
OUT_DIR = Path("data")
ECO_DIR = OUT_DIR / "ecosystems"
ALPHA_DIR = OUT_DIR / "alpha"
PAUSE = 0.5                          # seconds between two model requests (server courtesy)

# Keywords used to spot marine models from EcoBase metadata.
MARINE_KEYWORDS = ("marine", "sea", "ocean", "coastal", "estuar", "shelf", "reef")

# Metadata columns that may hold the ecosystem type. Adjust after inspecting
# model_list.columns once (see explore_metadata()).
ECOSYSTEM_COLS = ("ecosystem_type", "model_type", "ecosystem", "environment")

# Columns that may hold the model's numeric id.
MODEL_ID_COLS = ("model_number", "no_model", "model_num", "num_model", "id")

# Columns that may hold the ecosystem's human-readable name.
MODEL_NAME_COLS = (
    "model_name", "name", "ecosystem", "model_descr", "description", "area_name",
)

# Possible tags for a taxon's name inside taxon_descr.
TAXON_NAME_TAGS = ("taxon_name", "sciname", "scientific_name", "name", "species")

CATCH_COLS = ("catch", "catches", "landings", "y", "total_catch")

# --- Lotka-Volterra closure ---------------------------------------------------------
SELF_LIMITATION = 0.0    # alpha_ii written into the matrix (outside of cannibalism)
ALPHA_SELF = 0.7         # self-regulation recipe: C_alpha * B = ALPHA_SELF * |Int|

# EcoBase encodes missing Ecopath values (e.g. P/B, Q/B for detritus groups)
# with a sentinel of -9999 rather than leaving the field empty.
SENTINEL = -9000.0

# --- Quality filters used to decide whether a model is worth keeping ---------------
MIN_GROUPS = 10          # below this, downstream regressions are meaningless
MIN_TL_FILL = 0.8
MIN_BIOMASS_FILL = 0.8
MIN_PB_QB_FILL = 0.8
MIN_CONNECTANCE = 0.05
MIN_TL_MAX = 2.5
REQUIRE_DIET = True


# =====================================================================================
# 2. LOW-LEVEL HTTP / XML CLIENT
# =====================================================================================

def fetch_xml(url):
    """Fetch a URL and return the root of the parsed XML tree."""
    try:
        response = SESSION.get(url, proxies=PROXIES, verify=VERIFY_SSL, timeout=TIMEOUT)
        response.raise_for_status()
    except requests.exceptions.ProxyError as exc:
        raise RuntimeError(
            f"Could not reach proxy {INTERNAL_PROXY}. It is only reachable from "
            "the institute's network: rerun without ECOBASE_PROXY for a direct "
            "connection."
        ) from exc

    root = ET.fromstring(response.content)
    strip_namespaces(root)
    return root


def strip_namespaces(root):
    """Remove XML namespaces so tags can be queried as .//group instead of
    .//{uri}group (ElementTree has no namespace-agnostic XPath)."""
    for element in root.iter():
        if isinstance(element.tag, str) and "}" in element.tag:
            element.tag = element.tag.split("}", 1)[1]


def fetch_xml_cached(url, cache_name):
    """Like fetch_xml(), but keeps the XML on disk.

    Avoids re-downloading ~400 models on every run, and makes the extraction
    reproducible even if EcoBase's live content changes later.
    """
    CACHE_DIR.mkdir(exist_ok=True)
    path = CACHE_DIR / f"{cache_name}.xml"

    if path.exists():
        root = ET.fromstring(path.read_bytes())
        strip_namespaces(root)
        return root

    root = fetch_xml(url)
    path.write_bytes(ET.tostring(root, encoding="utf-8"))
    return root


def node_to_dict(node, exclude=()):
    """Convert the direct children of an XML node into a {tag: text} dict.

    `exclude` skips complex sub-trees (diet_descr, taxon_descr, ...) that
    need their own parsing logic.
    """
    return {
        child.tag: (child.text.strip() if child.text else None)
        for child in node
        if child.tag not in exclude
    }


def to_numeric(df, columns):
    """Coerce the given columns to numeric in place, ignoring absent ones."""
    for column in columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
    return df


# =====================================================================================
# 3. MODEL LIST AND MARINE FILTER
# =====================================================================================

def get_model_list():
    """List of all EcoBase models whose dissemination is allowed."""
    root = fetch_xml(f"{BASE_URL}/soap-client_3.php")
    models = [node_to_dict(node) for node in root.iter("model")]
    df = pd.DataFrame(models)
    if "dissemination_allow" in df.columns:
        df = df[df["dissemination_allow"] == "true"].reset_index(drop=True)
    return df


def explore_metadata(model_list):
    """Print available metadata columns, to help calibrate ECOSYSTEM_COLS and
    MODEL_ID_COLS against EcoBase's actual (undocumented) schema."""
    print("model_list columns:")
    for col in model_list.columns:
        examples = model_list[col].dropna().unique()[:4]
        print(f"  {col:<30} e.g. {list(examples)}")


def find_column(df, candidates):
    """Return the first candidate column name present in df, or None."""
    for name in candidates:
        if name in df.columns:
            return name
    return None


def filter_marine(model_list):
    """Subset of models classified as marine.

    Looks for marine keywords in the ecosystem-type column if one is found,
    otherwise falls back to searching every text column (more permissive:
    worth checking manually afterwards).
    """
    col = find_column(model_list, ECOSYSTEM_COLS)
    pattern = "|".join(MARINE_KEYWORDS)

    if col is not None:
        mask = model_list[col].fillna("").str.lower().str.contains(pattern)
        print(f"Marine filter applied on column '{col}'")
    else:
        print("WARNING: no recognized ecosystem-type column.")
        print("Falling back to a keyword search over all text columns.")
        text = model_list.astype(str).apply(lambda row: " ".join(row).lower(), axis=1)
        mask = text.str.contains(pattern)

    return model_list[mask].reset_index(drop=True)


# =====================================================================================
# 4. PER-MODEL PARSING (cached): functional groups, diet matrix, Ecopath outputs
# =====================================================================================

def parse_model_input(model_number):
    """Return (groups_df, diet_df, taxa_df) for one model.

    groups_df : one row per functional group (biomass, P/B, Q/B, EE, ...)
    diet_df   : long format, predator_seq -> prey_seq -> proportion
    taxa_df   : taxonomic composition of each group (from taxon_descr)
    """
    root = fetch_xml_cached(
        f"{BASE_URL}/soap-client.php?no_model={model_number}", f"input_{model_number}"
    )
    groups = list(root.iter("group"))
    nested = ("diet_descr", "taxon_descr", "pedigree_assignment_descr")

    groups_df = pd.DataFrame([node_to_dict(g, exclude=nested) for g in groups])
    to_numeric(groups_df, ["group_seq", "biomass", "pb", "qb", "ee", "pp"])

    diet_rows, taxa_rows = [], []
    for group in groups:
        seq = pd.to_numeric(group.findtext("group_seq"), errors="coerce")
        name = group.findtext("group_name")

        for diet in group.findall(".//diet_descr/diet"):
            diet_rows.append({
                "predator_seq": seq,
                "predator": name,
                "prey_seq": pd.to_numeric(diet.findtext("prey_seq"), errors="coerce"),
                "proportion": pd.to_numeric(diet.findtext("proportion"), errors="coerce"),
            })

        for taxon in group.findall(".//taxon_descr/*"):
            record = node_to_dict(taxon)
            record["group_seq"] = seq
            record["group_name"] = name
            taxa_rows.append(record)

    return groups_df, pd.DataFrame(diet_rows), pd.DataFrame(taxa_rows)


def parse_model_output(model_number):
    """Ecopath-computed results for one model: trophic level, EE, biomass, ..."""
    root = fetch_xml_cached(
        f"{BASE_URL}/soap-client_output.php?no_model={model_number}", f"output_{model_number}"
    )
    df = pd.DataFrame([node_to_dict(node) for node in root.iter("group")])

    # Convert to numeric any column that is mostly numeric, without assuming
    # a fixed schema (EcoBase output columns vary across model versions).
    for col in df.columns:
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.notna().sum() > 0.8 * len(df):
            df[col] = converted
    return df


def build_diet_matrix(diet_df):
    """Pivot a long-format diet table into prey (rows) x predator (columns)."""
    return (
        diet_df.pivot_table(
            index="prey_name", columns="predator", values="proportion",
            aggfunc="sum", fill_value=0,
        )
        .rename_axis(index=None, columns=None)
        .reset_index()
        .rename(columns={"index": "prey_name"})
    )


# =====================================================================================
# 5. LIGHTWEIGHT PER-MODEL INDICATORS (quick survey, no interaction matrix)
# =====================================================================================

def omnivory_index(diet_df, tl_by_seq):
    """Per-consumer omnivory index (Pauly et al. 1993):

        OI_i = sum_j  DC_ij * (TL_j - (TL_i - 1))^2

    Variance of prey trophic levels: 0 = feeds on a single level, higher
    values = diet spread across several levels.
    """
    if diet_df.empty:
        return pd.Series(dtype=float)

    df = diet_df.copy()
    df["tl_prey"] = df["prey_seq"].map(tl_by_seq)
    df["tl_pred"] = df["predator_seq"].map(tl_by_seq)
    df = df.dropna(subset=["tl_prey", "tl_pred", "proportion"])

    df["contrib"] = df["proportion"] * (df["tl_prey"] - (df["tl_pred"] - 1)) ** 2
    return df.groupby("predator_seq")["contrib"].sum()


def system_omnivory_index(oi, consumption):
    """System-level omnivory index: OI averaged, weighted by log(Q_i).

    Standard EwE weighting. Groups with total consumption below 1
    (negative log) are dropped to avoid negative weights.
    """
    df = pd.DataFrame({"oi": oi, "q": consumption}).dropna()
    df = df[df["q"] > 1]
    if df.empty:
        return np.nan
    weights = np.log(df["q"])
    return float((df["oi"] * weights).sum() / weights.sum())


def model_indicators(model_number):
    """One summary row for a model: group/taxa counts, trophic levels, omnivory.

    Lighter-weight than species_table(): it does not build the interaction
    matrix, so it's a fast way to survey many models before committing to a
    full extraction. Raises on a model EcoBase can't serve.
    """
    groups_df, diet_df, taxa_df = parse_model_input(model_number)
    output_df = parse_model_output(model_number)

    tl_by_seq = {}
    if {"group_seq", "tl"}.issubset(output_df.columns):
        tl_by_seq = output_df.set_index("group_seq")["tl"].to_dict()
    tl = pd.Series(tl_by_seq, dtype=float).dropna()

    biomass = qb = None
    if "biomass" in output_df.columns and "group_seq" in output_df.columns:
        biomass = output_df.set_index("group_seq")["biomass"]
    if "qb" in output_df.columns and "group_seq" in output_df.columns:
        qb = output_df.set_index("group_seq")["qb"]

    tl_weighted = np.nan
    if biomass is not None and len(tl):
        common = tl.index.intersection(biomass.dropna().index)
        if len(common) and biomass[common].sum() > 0:
            tl_weighted = float((tl[common] * biomass[common]).sum() / biomass[common].sum())

    # Reuse EcoBase's own omnivory column when present, otherwise compute it.
    oi_col = next(
        (c for c in output_df.columns if c.lower() in ("oi", "omnivory", "omnivory_index")), None
    )
    if oi_col and "group_seq" in output_df.columns:
        oi = output_df.set_index("group_seq")[oi_col].astype(float)
        oi_source = f"EcoBase ({oi_col})"
    else:
        oi = omnivory_index(diet_df, tl_by_seq)
        oi_source = "computed from diet matrix"

    consumption = (qb * biomass) if (qb is not None and biomass is not None) else None
    soi = system_omnivory_index(oi, consumption) if consumption is not None else np.nan

    n_taxa = np.nan
    if not taxa_df.empty:
        name_col = find_column(taxa_df, TAXON_NAME_TAGS)
        n_taxa = taxa_df[name_col].dropna().nunique() if name_col else len(taxa_df)

    return {
        "model_number": model_number,
        "n_groups": len(groups_df),
        "n_taxa": n_taxa,
        "tl_mean": float(tl.mean()) if len(tl) else np.nan,
        "tl_mean_biomass_weighted": tl_weighted,
        "tl_max": float(tl.max()) if len(tl) else np.nan,
        "oi_mean": float(oi.mean()) if len(oi) else np.nan,
        "oi_max": float(oi.max()) if len(oi) else np.nan,
        "system_omnivory_index": soi,
        "oi_source": oi_source,
        "n_diet_links": len(diet_df),
    }


# =====================================================================================
# 6. FULL EXTRACTION: per-species table + alpha_ij interaction matrix
# =====================================================================================
#
# Ecopath notation, per group i:
#   B_i   biomass (t/km^2)            PB_i  production/biomass (yr^-1)
#   QB_i  consumption/biomass         EE_i  ecotrophic efficiency
#   DC_ij share of i in j's diet
#
# Derived quantities:
#   Q_i = QB_i * B_i,   P_i = PB_i * B_i,   Q_ij = DC_ij * Q_j
#
# --- e: conversion efficiency -------------------------------------------------------
#   e_i = P_i / Q_i = PB_i / QB_i (Ecopath's GE). NaN if Q_i = 0.
#
# --- alpha_ij: Lotka-Volterra interaction matrix ------------------------------------
#   Model:  dB_i/dt = B_i * (r_i + sum_j alpha_ij * B_j)
#   For a prey i eaten by a predator j:
#       alpha_ij = -Q_ij / (B_i * B_j)          effect of the predator on the prey
#       alpha_ji = +e_j * Q_ij / (B_i * B_j)    predator's gain
#   Diagonal left at SELF_LIMITATION (0 by default).
#
# --- Int_i: net interspecific effect -------------------------------------------
#   Int_i = sum_{j != i} alpha_ij * B_j
#   Must be weighted by prey biomass to be homogeneous to a rate (alpha has
#   units of biomass^-1 * time^-1); an unweighted sum is not comparable to r.
#   Decomposes as Int_i = realised P_B_i - M2_i / B_i, i.e. the gain drawn
#   from modelled prey minus the predation mortality rate.
#
# --- r: two conventions, both reported ----------------------------------------
#   r_physio : producers      r_i = +PB_i
#              consumers      r_i = -[PB_i * (1 - EE_i) + Y_i / B_i]
#              (the fishing term is only added when catches are available;
#               otherwise `fishing_available` is False)
#   r_alpha  : self-regulation recipe, guarantees N* = B exactly
#              C_alpha_i * B_i = ALPHA_SELF * |Int_i|
#              r_alpha_i       = C_alpha_i * B_i - Int_i
#   Under r_physio, observed biomasses are generally NOT a fixed point: by
#   the Ecopath balance P = M0 + M2 + Y + BA + E, the residual r_physio_i +
#   Int_i equals Y_i / B_i (fishing mortality), not zero.
#
# --- Self-regulation ----------------------------------------------------------------
#   C_alpha_i = ALPHA_SELF * |Int_i| / B_i. ALPHA_SELF is not directly
#   measurable; its value strongly affects downstream dynamics and should be
#   swept in later analyses.
#
# --- Omnivory (Pauly et al. 1993) ---------------------------------------------------
#   OI_predator_i = sum_j w_ij * (TL_j - (TL_i - 1))^2, w = renormalised diet
#   OI_prey_i     = variance of predator TLs, weighted by predation flow
# =====================================================================================


def slugify(text, fallback="ecosystem", maxlen=80):
    """'Bay of Biscay (Lassalle et al. 2012)' -> 'bay_of_biscay_lassalle_et_al_2012'."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return fallback
    text = unicodedata.normalize("NFKD", str(text).strip())
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return (re.sub(r"_+", "_", text)[:maxlen] or fallback)


def clean_sentinels(series):
    """Convert Ecopath's missing-value sentinel (-9999) to NaN."""
    s = pd.to_numeric(series, errors="coerce")
    return s.where(s > SENTINEL)


def classify_groups(pp):
    """Classify functional groups from Ecopath's `pp` (producer proportion).

    pp == 1  -> strict producer
    0<pp<1   -> mixotroph
    pp >= 2  -> detritus (Ecopath's own encoding; NOT a producer even though
                pp >= 1 would naively suggest it)
    else     -> consumer
    """
    pp = pd.to_numeric(pp, errors="coerce")
    is_detritus = pp >= 2
    is_producer = (pp == 1) & ~is_detritus
    is_mixo = (pp > 0) & (pp < 1)
    is_consumer = ~(is_producer | is_mixo | is_detritus)
    return is_producer, is_mixo, is_consumer, is_detritus


def species_table(model_number):
    """Build the per-species table, the alpha_ij matrix, and an audit dict
    for one EcoBase model."""
    groups_in, diet, _taxa = parse_model_input(model_number)
    out = parse_model_output(model_number)

    base = out.copy()
    if "group_seq" not in base.columns:
        raise ValueError("group_seq missing from model output")

    extra = [c for c in ("pp",) + CATCH_COLS if c in groups_in.columns]
    if extra:
        base = base.merge(
            groups_in[["group_seq"] + extra], on="group_seq", how="left", suffixes=("", "_in")
        )
    if "pp" not in base.columns:
        base["pp"] = np.nan

    for col in ("tl", "biomass", "pb", "qb", "ee", "pp"):
        if col not in base.columns:
            base[col] = np.nan

    base = base.set_index("group_seq")
    S = len(base)

    # Clean sentinel values BEFORE any downstream computation.
    TL = clean_sentinels(base["tl"])
    B = clean_sentinels(base["biomass"])
    PB = clean_sentinels(base["pb"])
    QB = clean_sentinels(base["qb"])
    EE = clean_sentinels(base["ee"])
    n_sentinel = int(
        (pd.to_numeric(base[["tl", "biomass", "pb", "qb"]].stack(), errors="coerce")
         <= SENTINEL).sum()
    )

    is_producer, is_mixo, is_consumer, is_detritus = classify_groups(base["pp"])
    # Detritus neither produces nor consumes: force clean zeros rather than
    # keeping whatever placeholder value Ecopath stored.
    PB = PB.where(~is_detritus, 0.0)
    QB = QB.where(~is_detritus, 0.0)

    Q = (QB * B).fillna(0.0)
    P = PB * B
    e = (PB / QB).replace([np.inf, -np.inf], np.nan)
    e = e.where(~(is_producer | is_detritus))          # undefined without consumption

    catch_col = find_column(base.reset_index(), CATCH_COLS)
    fishing_available = catch_col is not None
    Y = clean_sentinels(base[catch_col]).fillna(0.0) if fishing_available \
        else pd.Series(0.0, index=base.index)

    # --- Interaction matrix -------------------------------------------------------
    alpha = pd.DataFrame(0.0, index=base.index, columns=base.index)
    np.fill_diagonal(alpha.values, SELF_LIMITATION)
    cannibalism = pd.Series(0.0, index=base.index)
    n_links = pd.Series(0, index=base.index, dtype=int)
    n_skipped_e = 0
    diet_used = pd.Series(0.0, index=base.index)
    diet_total = pd.Series(0.0, index=base.index)

    if not diet.empty:
        d = diet.dropna(subset=["predator_seq", "prey_seq", "proportion"])
        for _, row in d.iterrows():
            j, i = row["predator_seq"], row["prey_seq"]   # j eats i
            p = float(row["proportion"])
            if p <= 0 or j not in alpha.index:
                continue
            diet_total[j] += p
            if i not in alpha.index:
                continue                                  # import: goes into r instead

            e_j = e.get(j, np.nan)
            if not np.isfinite(e_j):
                # Conversion efficiency unknown: the predator's gain can't be
                # computed, so skip the link entirely rather than writing
                # only the prey's loss (which would make the link purely
                # destructive and violate mass balance).
                n_skipped_e += 1
                continue

            Q_ij = p * Q.get(j, np.nan)
            denom = B.get(i, np.nan) * B.get(j, np.nan)
            if not np.isfinite(Q_ij) or not np.isfinite(denom) or denom == 0:
                continue

            coef = Q_ij / denom
            diet_used[j] += p
            if i == j:
                # Cannibalism: i == j means both assignments below would hit
                # the same diagonal cell and clobber SELF_LIMITATION, so it
                # is tracked separately instead.
                cannibalism[i] += -coef * (1.0 - e_j)
            else:
                alpha.loc[i, j] += -coef
                alpha.loc[j, i] += coef * e_j
                n_links[i] += 1
                n_links[j] += 1

    L = int(n_links.sum() / 2)
    connectance = L / (S ** 2) if S else np.nan

    off_diag = alpha.copy()
    np.fill_diagonal(off_diag.values, 0.0)
    interspecific_effect = off_diag.mul(B, axis=1).sum(axis=1)

    # --- r, C_alpha -----------------------------------------------------------------
    r_physio = pd.Series(np.nan, index=base.index, dtype=float)
    r_physio[is_producer | is_mixo] = PB[is_producer | is_mixo]
    m = is_consumer
    r_physio[m] = -(PB[m] * (1 - EE[m]) + (Y[m] / B[m]).replace([np.inf, -np.inf], np.nan))
    r_physio[is_detritus] = 0.0

    absInt = interspecific_effect.abs()
    C_alpha = (ALPHA_SELF * absInt / B).replace([np.inf, -np.inf], np.nan)
    r_alpha = ALPHA_SELF * absInt - interspecific_effect

    # Equilibrium residual under the physiological convention: should equal
    # Y/B (fishing mortality), hence be >= 0 for an unfished consumer.
    residual = r_physio + interspecific_effect

    # --- Omnivory ---------------------------------------------------------------
    oi_pred = pd.Series(np.nan, index=base.index, dtype=float)
    oi_prey = pd.Series(np.nan, index=base.index, dtype=float)
    diet_covered = pd.Series(np.nan, index=base.index, dtype=float)

    if not diet.empty:
        d = diet.dropna(subset=["predator_seq", "prey_seq", "proportion"]).copy()
        d["tl_prey"] = d["prey_seq"].map(TL)
        d["tl_pred"] = d["predator_seq"].map(TL)
        dd = d.dropna(subset=["tl_prey", "tl_pred"])

        # Diet proportions sum to 1 including import and detritus; dropping
        # prey without a trophic level breaks that sum and would understate
        # omnivory unless renormalised. `diet_covered` reports how much of
        # the original diet survived the filter.
        tot = dd.groupby("predator_seq")["proportion"].transform("sum")
        raw_total = d.groupby("predator_seq")["proportion"].sum()
        kept_total = dd.groupby("predator_seq")["proportion"].sum()
        diet_covered.update((kept_total / raw_total).replace([np.inf, -np.inf], np.nan))
        w = dd["proportion"] / tot.replace(0, np.nan)

        contrib = w * (dd["tl_prey"] - (dd["tl_pred"] - 1)) ** 2
        oi_pred.update(contrib.groupby(dd["predator_seq"]).sum())

        dd = dd.assign(flow=dd["proportion"] * dd["predator_seq"].map(Q))
        for prey_seq, grp in dd.groupby("prey_seq"):
            total = grp["flow"].sum()
            tl_i = TL.get(prey_seq, np.nan)
            if not np.isfinite(total) or total <= 0 or not np.isfinite(tl_i):
                continue
            wp = grp["flow"] / total
            oi_prey[prey_seq] = float((wp * (grp["tl_pred"] - (tl_i + 1)) ** 2).sum())

    name_col = next((c for c in ("group_name", "name", "group") if c in base.columns), None)

    table = pd.DataFrame({
        "model_number": model_number,
        "group_seq": base.index,
        "Species": base[name_col] if name_col else base.index.astype(str),
        "TL": TL, "Biomass": B, "Q": Q, "Q_B": QB, "P_B": PB, "Production": P,
        "EE": EE, "e": e,
        "Interspecific_effect": interspecific_effect,
        "r_physio": r_physio, "r_alpha": r_alpha, "C_alpha": C_alpha,
        "residual_physio": residual,
        "cannibalism": cannibalism,
        "degree_norm": n_links / S if S else np.nan,
        "connectance": connectance,
        "OI_predator": oi_pred, "OI_prey": oi_prey,
        "diet_covered": diet_covered,
        "is_producer": is_producer, "is_mixotroph": is_mixo,
        "is_detritus": is_detritus,
        "n_links": n_links,
        "fishing_available": fishing_available,
        "alpha_self_used": ALPHA_SELF,
    }).reset_index(drop=True)

    audit = {
        "model_number": model_number, "n_species": S, "n_links": L,
        "connectance": connectance,
        "n_sentinel_cleaned": n_sentinel,
        "n_detritus": int(is_detritus.sum()),
        "n_producers": int(is_producer.sum()),
        "n_links_skipped_no_e": n_skipped_e,
        "n_cannibal": int((cannibalism != 0).sum()),
        "diet_covered_median": float(np.nanmedian(diet_covered)),
        "tl_max": float(TL.max()),
        # r_physio's residual should be >= 0 for consumers (it equals Y/B).
        "residual_negative_frac": float((residual[is_consumer] < -1e-9).mean()),
        "residual_median": float(np.nanmedian(residual[is_consumer])),
        # Sign check: alpha_ij and alpha_ji should never both be positive.
        "sign_violations": int(((off_diag.values > 0) & (off_diag.values.T > 0)).sum() / 2),
    }
    return table, alpha, audit


def meets_criteria(table):
    """(bool, reason). All quality filters that decide if a model is kept."""
    n = len(table)
    if n < MIN_GROUPS:
        return False, f"only {n} groups (< {MIN_GROUPS})"
    for col, threshold in (("TL", MIN_TL_FILL), ("Biomass", MIN_BIOMASS_FILL),
                           ("Q_B", MIN_PB_QB_FILL), ("P_B", MIN_PB_QB_FILL)):
        fill = table[col].notna().mean()
        if fill < threshold:
            return False, f"{col} filled at {fill:.0%} (< {threshold:.0%})"
    if REQUIRE_DIET and table["n_links"].sum() == 0:
        return False, "no trophic link"
    conn = float(table["connectance"].iloc[0])
    if not np.isfinite(conn) or conn < MIN_CONNECTANCE:
        return False, f"connectance {conn:.3f} (< {MIN_CONNECTANCE})"
    tl_max = table["TL"].max()
    if not np.isfinite(tl_max) or tl_max < MIN_TL_MAX:
        return False, f"tl_max = {tl_max} (< {MIN_TL_MAX})"
    return True, ""


# =====================================================================================
# 7. MAIN PIPELINE
# =====================================================================================

def main():
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 60)
    for d in (OUT_DIR, ECO_DIR, ALPHA_DIR):
        d.mkdir(parents=True, exist_ok=True)

    print(f"Proxy: {'yes (' + INTERNAL_PROXY + ')' if USE_PROXY else 'no (direct connection)'}")

    marine_models = filter_marine(get_model_list())
    print(f"{len(marine_models)} marine models")

    id_col = find_column(marine_models, MODEL_ID_COLS)
    if id_col is None:
        raise SystemExit(f"No model-number column found. Columns: {list(marine_models.columns)}")
    name_col = find_column(marine_models, MODEL_NAME_COLS)
    if name_col is None:
        print("WARNING: no ecosystem-name column found, will number models instead.")

    marine_models = marine_models.copy()
    marine_models["model_number"] = pd.to_numeric(marine_models[id_col], errors="coerce")
    marine_models = marine_models.dropna(subset=["model_number"])
    marine_models["model_number"] = marine_models["model_number"].astype(int)

    tables, failures, rejected, index_rows, audits = [], [], [], [], []
    total = len(marine_models)

    for i, (_, meta) in enumerate(marine_models.iterrows(), 1):
        num = meta["model_number"]
        name = meta[name_col] if name_col else None
        label = f"{slugify(name)}_{num}"

        try:
            table, alpha, audit = species_table(num)
        except Exception as exc:
            failures.append({"model_number": num, "ecosystem": name,
                             "error": f"{type(exc).__name__}: {exc}"[:150]})
            print(f"[{i}/{total}] {label}: FAILED ({type(exc).__name__})")
            time.sleep(PAUSE)
            continue

        audit["ecosystem"] = name
        audits.append(audit)

        ok, reason = meets_criteria(table)
        if not ok:
            rejected.append({"model_number": num, "ecosystem": name, "reason": reason})
            print(f"[{i}/{total}] {label}: rejected ({reason})")
            time.sleep(PAUSE)
            continue

        table = table.copy()
        table.insert(1, "ecosystem", name)
        path = ECO_DIR / f"{label}.csv"
        table.to_csv(path, index=False)
        alpha.to_csv(ALPHA_DIR / f"alpha_{label}.csv")
        tables.append(table)

        index_rows.append({
            "model_number": num, "ecosystem": name, "file": path.name,
            "n_species": len(table), "n_links": audit["n_links"],
            "connectance": audit["connectance"], "tl_max": audit["tl_max"],
            "n_detritus": audit["n_detritus"],
            "diet_covered_median": audit["diet_covered_median"],
        })
        flag = " [!]" if audit["residual_negative_frac"] > 0.05 else ""
        print(f"[{i}/{total}] {label}: {len(table)} groups -> {path.name}{flag}")
        time.sleep(PAUSE)

    if not tables:
        raise SystemExit("No ecosystem met the quality criteria.")

    species = pd.concat(tables, ignore_index=True)
    species = species.merge(marine_models, on="model_number", how="left", suffixes=("", "_meta"))
    species.to_csv(OUT_DIR / "ecobase_species_all.csv", index=False)
    index_df = pd.DataFrame(index_rows)
    index_df.to_csv(OUT_DIR / "index_ecosystems.csv", index=False)
    audit_df = pd.DataFrame(audits)
    audit_df.to_csv(OUT_DIR / "extraction_audit.csv", index=False)
    if failures:
        pd.DataFrame(failures).to_csv(OUT_DIR / "ecobase_species_failed.csv", index=False)
    if rejected:
        pd.DataFrame(rejected).to_csv(OUT_DIR / "ecobase_species_rejected.csv", index=False)

    print(f"\n{len(index_df)} ecosystems kept, {len(rejected)} rejected, {len(failures)} failed")

    # --- Global consistency checks -------------------------------------------------
    print("\nAUDIT")
    bad = audit_df[audit_df["residual_negative_frac"] > 0.05]
    print(f"  equilibrium residual negative on > 5% of consumers: "
          f"{len(bad)}/{len(audit_df)} models")
    if len(bad):
        print("    (expected when catches are unavailable: the residual is then -Y/B)")
    print(f"  sign-inconsistent pairs (alpha_ij and alpha_ji both > 0): "
          f"{int(audit_df['sign_violations'].sum())}")
    print(f"  links skipped for unknown efficiency: {int(audit_df['n_links_skipped_no_e'].sum())}")
    print(f"  sentinel values cleaned: {int(audit_df['n_sentinel_cleaned'].sum())}")
    print(f"  median diet coverage: {audit_df['diet_covered_median'].median():.2f}")
    print(f"  catches available: {bool(species['fishing_available'].any())}")

    print("\nFill rate (%):")
    cols = ["TL", "Biomass", "Q_B", "P_B", "EE", "e", "Interspecific_effect",
            "r_physio", "r_alpha", "C_alpha", "OI_predator", "OI_prey"]
    print((species[cols].notna().mean() * 100).round(1).to_string())


if __name__ == "__main__":
    main()
