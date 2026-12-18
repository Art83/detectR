"""
Depth ladder: does the sequence only score (p_seq) rank MS detection the same
way across reference experiments, and where does each reference cut?
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from references import fluid_contexts

SEED, N_BOOT, AUC_MIN, NEST_MIN = 20261210, 1000, 0.60, 0.90
BEIMERS_ORDER = ["plasma_neat", "plasma_acid_depleted", "plasma_magnet",
                 "plasma_enrichplus", "plasma_seer_xt"]
BORRAS_ORDER = ["neat", "enrich50", "enrich150", "enrich500"]
BORRAS_INSTRUMENTS = ["eclipse", "astral30", "astral60"]
SPOT = {"P02768": "ALB", "P01024": "C3", "P04114": "APOB", "O95568": "METTL18",
        "P62807": "H2BC4", "P01834": "IGKC"}


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def ms_rows(ref, universe):
    rows = []
    for (r, ctx), d in ref.groupby(["reference", "context"]):
        n_rep = int(d.n_rep.iloc[0])
        det = d.set_index("uniprot")
        u = pd.DataFrame({"uniprot": sorted(universe)})
        u["detected"] = u.uniprot.map(det.n_rep_unique >= np.ceil(n_rep / 2)).fillna(False).astype(bool)
        u["shared_only"] = u.uniprot.map(det.shared_only).fillna(False).astype(bool)
        u["n_rep_unique"] = u.uniprot.map(det.n_rep_unique).fillna(0).astype(int)
        u["n_rep"] = n_rep
        rows.append(u.assign(reference=r, context=ctx))
    return rows


def load_refs(ref_dir, tab):
    cen = pd.read_csv(tab / "proteome_census.tsv", sep="\t", usecols=["uniprot", "ensg", "p_seq"])
    ensg2acc = cen.dropna(subset=["ensg"]).drop_duplicates("ensg").set_index("ensg")["uniprot"]
    rows = []

    # CSF and plasma: the non-disease contexts of the 16 fluid studies; each fluid's
    # universe is every accession seen uniquely in at least one run of any of its studies
    fl = fluid_contexts(Path(ref_dir).parent)
    for mx, f in fl.groupby("matrix"):
        rows += ms_rows(f, set(f.loc[f.n_rep_unique >= 1, "uniprot"]))

    # tissue and brain MS references, universe = all reviewed proteins
    every = set(cen.uniprot)
    for ref in [pd.read_csv(ref_dir / "ref_wang_ms.tsv", sep="\t"),
                pd.read_csv(ref_dir / "ref_carlyle_ms.tsv", sep="\t")]:
        rows += ms_rows(ref, every)

    # GTEx tissues, universe = IHC present
    g = pd.read_csv(tab / "grid.tsv", sep="\t", usecols=["ensg", "tissue", "ihc_status", "gtex_status"])
    g = g[g.ihc_status == "present"].copy()
    g["uniprot"] = g.ensg.map(ensg2acc)
    g = g.dropna(subset=["uniprot"])
    for t, d in g.groupby("tissue"):
        d = d.drop_duplicates("uniprot")
        rows.append(pd.DataFrame({
            "uniprot": d.uniprot, "detected": d.gtex_status == "measured", "shared_only": False,
            "n_rep_unique": np.nan, "n_rep": np.nan,
            "reference": "gtex", "context": t}))

    # PeptideAtlas whole-body ceiling, universe = all reviewed proteins
    pa = pd.read_csv(tab / "peptideatlas_per_gene.tsv", sep="\t", usecols=["uniprot", "pa_observed"])
    pa = pa.dropna(subset=["uniprot"]).drop_duplicates("uniprot").set_index("uniprot")["pa_observed"]
    u = cen[["uniprot"]].copy()
    u["detected"] = u.uniprot.map(pa).fillna(0).astype(int) == 1
    rows.append(u.assign(shared_only=False, n_rep_unique=np.nan, n_rep=np.nan,
                         reference="peptideatlas", context="whole_body"))

    long = pd.concat(rows, ignore_index=True)
    long = long.merge(cen[["uniprot", "p_seq"]], on="uniprot", how="left")
    return long


def auc(y, x):
    # Mann-Whitney form, ties counted as half
    r = rankdata(x)
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def boot_auc(y, x, rng):
    est = auc(y, x)
    n, bs = len(y), []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        if y[i].min() != y[i].max():
            bs.append(auc(y[i], x[i]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return est, lo, hi


def fit_logistic(y, z, iters=50):
    # unpenalised logistic regression of y on z by Newton steps
    X = np.column_stack([np.ones_like(z), z])
    b = np.zeros(2)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ b))
        w = p * (1 - p)
        step = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (y - p))
        b += step
        if np.abs(step).max() < 1e-8:
            break
    return b


def p50(y, x):
    b0, b1 = fit_logistic(y.astype(float), logit(x))
    return 1 / (1 + np.exp(b0 / b1)), b1


def boot_p50(y, x, rng):
    est, slope = p50(y, x)
    n, bs = len(y), []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        if y[i].min() != y[i].max():
            bs.append(p50(y[i], x[i])[0])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return est, lo, hi, slope


def ladder(long):
    rng = np.random.default_rng(SEED)
    out = []
    for (ref, ctx), d in long.groupby(["reference", "context"], sort=False):
        d = d.dropna(subset=["p_seq"])
        y, x = d.detected.to_numpy().astype(int), d.p_seq.to_numpy()
        r = dict(reference=ref, context=ctx, n_universe=len(d), n_detected=int(y.sum()),
                 frac_detected=y.mean(), n_shared_only=int(d.shared_only.sum()))
        r["auc"], r["auc_lo"], r["auc_hi"] = boot_auc(y, x, rng)
        r["informative"] = r["auc_lo"] > AUC_MIN
        if r["informative"]:
            r["p50"], r["p50_lo"], r["p50_hi"], r["slope"] = boot_p50(y, x, rng)
            r["p50_in_range"] = x.min() <= r["p50"] <= x.max()
        out.append(r)
    return pd.DataFrame(out)


def nesting(long):
    ladders = [("beimers2025", BEIMERS_ORDER)]
    ladders += [("borras2026", [f"csf_{p}_{i}" for p in BORRAS_ORDER]) for i in BORRAS_INSTRUMENTS]
    rows = []
    for ref, order in ladders:
        d = long[long.reference == ref]
        det = {c: set(g.loc[g.detected, "uniprot"]) for c, g in d.groupby("context")}
        for i, a in enumerate(order):
            for b in order[i + 1:]:
                rows.append(dict(reference=ref, shallow=a, deep=b, n_shallow=len(det[a]),
                                 share_in_deep=len(det[a] & det[b]) / max(len(det[a]), 1)))
    return pd.DataFrame(rows)


def main(detectr_root, blindms_root, ref_dir=None, out_dir=None):
    detectr_root, blindms_root = Path(detectr_root), Path(blindms_root)
    ref_dir = Path(ref_dir or detectr_root / "data-raw" / "out")
    out_dir = Path(out_dir or ref_dir)
    tab = blindms_root / "results" / "tables"
    long = load_refs(ref_dir, tab)
    lad = ladder(long)
    nest = nesting(long)
    out_dir.mkdir(parents=True, exist_ok=True)
    long.to_csv(out_dir / "ref_detection_long.tsv", sep="\t", index=False)
    lad.to_csv(out_dir / "depth_ladder.tsv", sep="\t", index=False)
    nest.to_csv(out_dir / "depth_nesting.tsv", sep="\t", index=False)

    L = ["DEPTH LADDER", "",
         f"rows {len(long):,}  accessions {long.uniprot.nunique():,}  "
         f"without p_seq {int(long.p_seq.isna().sum()):,}", "",
         f"p_seq ranking by reference (informative when the AUC lower bound > {AUC_MIN}):"]
    for r in lad.itertuples():
        line = (f"  {r.reference:12s} {r.context:36s} n {r.n_universe:6,}  detected {r.n_detected:6,} "
                f"({r.frac_detected:5.1%})  AUC {r.auc:.3f} [{r.auc_lo:.3f}, {r.auc_hi:.3f}]")
        if r.informative:
            line += f"  p50 {r.p50:.3f} [{r.p50_lo:.3f}, {r.p50_hi:.3f}]"
            if not r.p50_in_range:
                line += " (outside observed p_seq)"
        else:
            line += "  not informative"
        L.append(line)
    L += ["", f"nesting (share detected in the shallower workflow also detected in the deeper; "
               f"ladder holds at >= {NEST_MIN:.0%}):"]
    for r in nest.itertuples():
        flag = "" if r.share_in_deep >= NEST_MIN else "   below"
        L.append(f"  {r.reference:12s} {r.shallow:22s} -> {r.deep:22s} n {r.n_shallow:5,}  {r.share_in_deep:6.1%}{flag}")
    L += ["", "check, detected per Beimers, Sissala and Borràs context (unique in at least half the replicates):"]
    for (ref, ctx), d in long[long.reference.isin(["beimers2025", "sissala2025", "borras2026"])].groupby(["reference", "context"]):
        L.append(f"  {ref:12s} {ctx:28s} detected {int(d.detected.sum()):5,}  shared only {int(d.shared_only.sum()):4,}")
    L += ["", "spot checks (detected / shared only, by reference and context):"]
    sp = long[long.uniprot.isin(SPOT)].copy()
    sp["call"] = np.where(sp.detected, "det", np.where(sp.shared_only, "shared", "-"))
    for acc, gname in SPOT.items():
        s = sp[sp.uniprot == acc]
        calls = "  ".join(f"{c}:{v}" for c, v in zip(s.context, s.call))
        L.append(f"  {gname:8s} {calls if calls else 'not in any universe'}")
    text = "\n".join(L)
    (out_dir / "depth_ladder.txt").write_text(text)
    print(text)
    return long, lad, nest


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    main(root, root.parent / "blind_ms")
