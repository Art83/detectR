"""
The tables that paxckage reads and the rules it prints.(subject of change)

detect_protein   one row per reviewed protein: identity, PE level, the rule-only
                 seq_class, p_seq and its percentile, peptide counts, the
                 validation route and its peptides
detect_context   one row per protein, reference and context where that reference
                 observed the protein or could have. replicates detected uniquely,
                 detected at all, replicates in the reference, and one call
                 with a one-line reason
detect_consensus one row per protein, fluid and workflow: how many studies of that
                 workflow saw the protein routinely, saw it at all, a Jeffreys 95%
                 interval on the share, and the depth range of those studies
detect_rules     one row per reference and context: source, platform, preparation,
                 replicates, detection rule, protein grouping

Calls:
  unattributable  seq_class is inference_locked and every tryptic peptide is
                  shared with other genes: trypsin MS cannot name the protein, so
                  neither a detection nor a miss says anything. Locked proteins
                  with no sharer (trypsin gives no peptide in the length window,
                  62 proteins) take their call from the reference like any other,
                  and the reason says why the digest misses them
  routine         detected uniquely in at least half the replicates: a miss at
                  comparable depth is informative
  near_limit      detected uniquely in fewer than half: a miss is weakly informative.
                  In GTEx, also a TMT value more than 3 log2 below the reference
                  pool, since plexes mix eight tissues and impute a floor for
                  missing channels
  shared_only     seen only through peptides shared with other proteins: not
                  attributable at this depth
  not_seen        otherwise. In a GTEx tissue where IHC calls the protein present,
                  the reason says whether p_seq is above that tissue's cut-off from
                  03 (sequence favours detection, so abundance or the IHC call is
                  the likelier cause) or below it
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import beta

from references import fluid_contexts, metadata

UNIT = {"gtex": "", "peptideatlas": "", "wang2019": "", "carlyle2017": "donors"}
TISSUE_REFS = {"wang2019": "ref_wang_ms.tsv", "carlyle2017": "ref_carlyle_ms.tsv"}
CITATION = {   # from each PRIDE record's reference, or the DOI it lists
    "beimers2025": "Beimers et al. 2025 J Proteome Res 24:3074", "sissala2025": "Sissala et al. 2025 Commun Chem 8:327",
    "borras2026": "Borràs et al. 2026 J Proteomics 324:105575", "scalia2025": "Scalia et al. 2025 Mol Cell Proteomics 24:101025",
    "mun2023": "Mun et al. 2023 Proteomics 23:e2200507", "nielsen2025": "Nielsen et al. 2025 Nat Commun 16:9322",
    "nielsen2025_plasma": "Nielsen et al. 2025 Nat Commun 16:9322",
    "bader_pd": "PXD026491; PRIDE lists Bader et al. 2020 Mol Syst Biol 16:e9356", "dellar2024": "doi 10.1002/ana.27133",
    "pxd044274": "Dellar et al. 2024 J Neurochem 168:115", "pxd026802": "PXD026802; PRIDE lists Rydbirk et al. 2022 Cell Mol Life Sci 79:336",
    "monneuse2026": "PXD070072; no publication listed", "roger2025": "Roger et al. 2025 J Proteomics 321:105519",
    "roger2025_methods": "Roger et al. 2025 J Proteomics 321:105519", "bizzarri2025": "Bizzarri et al. 2025 Immun Ageing 22:34",
    "pxd066727": "Jóhönnuson et al. 2025 Clin Proteomics 22:29"}
DETECTION = {"peptide report": "precursor and run-wise protein group q < 0.01; uniqueness by exact sequence match "
                               "to reviewed proteins",
             "protein matrix": "protein group quantified in the run; unique when the group holds one reviewed protein",
             "imputed protein matrix": "Spectronaut value above the imputed floor; unique when the group holds one "
                                       "reviewed protein"}
WANG_IHC = {"brain": "cerebral_cortex", "colon": "colon", "heart": "heart", "liver": "liver",
            "lung": "lung", "pancreas": "pancreas", "spleen": "spleen", "stomach": "stomach",
            "testis": "testis"}   # Wang tissue -> grid tissue holding its HPA IHC call
WANG_TISSUES = ["tonsil", "liver", "spleen", "stomach", "brain", "lung", "testis", "duodenum",
                "small_intestine", "urinary_bladder", "gallbladder", "esophagus", "heart", "thyroid",
                "endometrium", "colon", "fallopian_tube", "kidney", "smooth_muscle", "bone_marrow",
                "prostate", "appendix", "pancreas", "ovary", "placenta", "rectum", "adipose",
                "lymph_node", "salivary_gland", "adrenal_gland"]
CARLYLE_REGIONS = ["amygdala", "cerebellar_cortex", "dlpfc", "hippocampus", "md_thalamus",
                   "striatum", "v1_cortex"]
HANDLING = r"^(KRT(1|2|9|10|2[5-8]|3[1-9]|40|7[1-9]|8[0-6])|KRTAP.*|FLG|FLG2|HRNR)$"
TMT_LOW = -3.0  # GTEx log2 level against the reference pool; my pick, see the sweep printed
SPOT = {"P35527": "KRT9", "P10636": "MAPT", "Q02817": "MUC2", "P02768": "ALB", "P01024": "C3", "O95568": "METTL18", "P04114": "APOB"}

RULES = [
    # reference, context, matrix, source, accession, platform, preparation, unit, detection, grouping
    ("peptideatlas", "whole_body", "whole body", "Human PeptideAtlas, whole-body build (via blind_ms)",
     "see blind_ms", "pooled public MS", "all sample types", "", "observed in the build", "PeptideAtlas"),
]


def unit_of(replicate_unit):
    if replicate_unit.startswith("prep replicates"):
        return "replicates"
    if replicate_unit.startswith("TMT sets"):
        return "TMT sets"
    return "samples"


def load_tables(detectr_root, blindms_root, ref_dir):
    tab = Path(blindms_root) / "results" / "tables"
    data_raw = Path(ref_dir).parent
    meta = metadata(data_raw)
    fl = fluid_contexts(data_raw, meta)
    tissue = [pd.read_csv(ref_dir / f, sep="\t").assign(matrix="tissue") for f in TISSUE_REFS.values()]
    cols = ["uniprot", "reference", "context", "n_rep_any", "n_rep_unique", "n_rep", "shared_only", "matrix"]
    return dict(
        meta=meta, fluids=fl,
        cen=pd.read_csv(tab / "proteome_census.tsv", sep="\t", usecols=["uniprot", "ensg", "pe"]),
        fp=pd.read_csv(tab / "features_protein.tsv", sep="\t", usecols=["ensg", "uniprot"]).dropna(),
        cls=pd.read_csv(tab / "sequence_class.tsv", sep="\t",
                        usecols=["uniprot", "gene", "seq_class", "p_seq", "p_seq_pct"]),
        rts=pd.read_csv(tab / "validation_routes_proteome.tsv", sep="\t"),
        grid=pd.read_csv(tab / "grid.tsv", sep="\t",
                         usecols=["ensg", "tissue", "ihc_status", "gtex_status", "gtex_level"]),
        pa=pd.read_csv(tab / "peptideatlas_per_gene.tsv", sep="\t", usecols=["uniprot", "pa_observed"]),
        refs=pd.concat([fl[cols]] + [t[cols] for t in tissue], ignore_index=True),
        ladder=pd.read_csv(ref_dir / "depth_ladder.tsv", sep="\t"),
    )


def build_protein(T):
    keep = ["uniprot", "route", "n_unique_tryptic", "n_clean_tryptic", "n_assay_tryptic",
            "assay_tryptic_peptides", "unique_tryptic_peptides", "n_shared_genes", "shared_with",
            "best_alt_protease", "n_assay_best_alt", "best_alt_peptides"]
    p = (T["cls"].merge(T["cen"], on="uniprot", how="left")
                 .merge(T["rts"][keep], on="uniprot", how="left"))
    p["handling_contaminant"] = p.gene.fillna("").str.split(";").str[0].str.strip().str.match(HANDLING)
    lead = ["uniprot", "gene", "ensg", "pe", "seq_class", "p_seq", "p_seq_pct", "handling_contaminant"]
    return p[lead + [c for c in p.columns if c not in lead]]


def ensg_map(T):
    fp = T["fp"].drop_duplicates("ensg").set_index("ensg")["uniprot"]
    cen = T["cen"].dropna(subset=["ensg"]).drop_duplicates("ensg").set_index("ensg")["uniprot"]
    return pd.concat([fp, cen[~cen.index.isin(fp.index)]])


def build_context(T):
    ensg2acc = ensg_map(T)
    rows = []
    g = T["grid"].copy()
    g["uniprot"] = g.ensg.map(ensg2acc)
    ihc = g.dropna(subset=["uniprot"]).drop_duplicates(["uniprot", "tissue"]).set_index(["uniprot", "tissue"]).ihc_status
    r = T["refs"]
    universe = sorted(T["cen"].uniprot)
    for (ref, ctx, mat), d in r.groupby(["reference", "context", "matrix"]):
        d = d.set_index("uniprot")
        u = pd.DataFrame({"uniprot": universe})
        u["n_rep_unique"] = u.uniprot.map(d.n_rep_unique).fillna(0).astype(int)
        u["n_rep_any"] = u.uniprot.map(d.n_rep_any).fillna(0).astype(int)
        u["n_rep"] = int(d.n_rep.iloc[0])
        u["ihc"] = ""
        if ref == "wang2019" and ctx in WANG_IHC:
            key = pd.MultiIndex.from_arrays([u.uniprot, [WANG_IHC[ctx]] * len(u)])
            u["ihc"] = ihc.reindex(key).fillna("not_in_grid").values
        rows.append(u.assign(reference=ref, context=ctx, matrix=mat))

    g = T["grid"].copy()
    g["uniprot"] = g.ensg.map(ensg2acc)
    print(f"GTEx genes without a reviewed protein, left out: {g.loc[g.uniprot.isna(), 'ensg'].nunique():,}")
    g = g.dropna(subset=["uniprot"]).drop_duplicates(["uniprot", "tissue"])
    det = (g.gtex_status == "measured").astype(int)
    rows.append(pd.DataFrame({"uniprot": g.uniprot, "n_rep_unique": det, "n_rep_any": det, "n_rep": 1,
                              "reference": "gtex", "context": g.tissue, "matrix": "tissue",
                              "ihc": g.ihc_status,
                              "tmt_level": g.gtex_level.where(det == 1)}))

    # PeptideAtlas whole body
    pa = T["pa"].dropna(subset=["uniprot"]).drop_duplicates("uniprot").set_index("uniprot")["pa_observed"]
    u = T["cen"][["uniprot"]].copy()
    u["n_rep_unique"] = u.uniprot.map(pa).fillna(0).astype(int)
    rows.append(u.assign(n_rep_any=u.n_rep_unique, n_rep=1, reference="peptideatlas",
                         context="whole_body", matrix="whole body", ihc=""))

    c = pd.concat(rows, ignore_index=True)
    c["shared_only"] = (c.n_rep_any > 0) & (c.n_rep_unique == 0)
    return c


def assign_calls(c, prot, ladder, units):
    c = c.merge(prot[["uniprot", "seq_class", "p_seq", "n_shared_genes", "shared_with", "handling_contaminant"]],
                on="uniprot", how="left")
    locked = c.seq_class == "inference_locked"
    sharers = c.n_shared_genes.fillna(0) > 0
    shared_lock = locked & sharers
    window_lock = locked & ~sharers
    tmt_low = c.tmt_level.fillna(0) < TMT_LOW
    half = np.ceil(c.n_rep / 2)
    call = np.select(
        [shared_lock,
         tmt_low,
         c.n_rep_unique >= half,
         c.n_rep_unique >= 1,
         c.shared_only],
        ["unattributable", "near_limit", "routine", "near_limit", "shared_only"], default="not_seen")
    c["call"] = call

    unit = c.reference.map(units)
    of = " of " + c.n_rep.astype(str) + " " + unit
    single = (unit == "") | (c.n_rep == 1)   # one observation: GTEx, Wang, PeptideAtlas, pooled libraries
    p50 = ladder[ladder.reference == "gtex"].set_index("context")["p50"]
    cut = c.context.map(p50)
    n_sh = c.n_shared_genes.fillna(0).astype(int)
    first = c.shared_with.fillna("").str.split(";").str[:5].str.join(", ")
    more = np.where(n_sh > 5, " and " + (n_sh - 5).astype(str) + " more", "")
    reason = np.select(
        [c.call == "unattributable", c.call == "routine", c.call == "near_limit", c.call == "shared_only"],
        ["every tryptic peptide is shared with " + n_sh.astype(str) + " other genes ("
         + first + more + "), so MS cannot name this protein",
         np.where(single, "seen in this reference",
                  "seen uniquely in " + c.n_rep_unique.astype(str) + of)
         + "; a miss at similar depth is informative",
         "seen uniquely in " + c.n_rep_unique.astype(str) + of + "; near the limit, a miss says little",
         "seen in " + c.n_rep_any.astype(str) + of + " only through peptides shared with other proteins"],
        default="not seen in this reference")
    reason = pd.Series(reason, index=c.index)
    reason[tmt_low & ~shared_lock] = (
        "TMT value " + c.tmt_level.round(1).astype(str)
        + " log2 against the GTEx reference pool; plexes mix eight tissues and"
          " impute a floor for missing channels, so the value may not come from this tissue")
    ns = c.call == "not_seen"
    tis = ns & (c.reference == "gtex")
    reason[tis & (c.ihc == "present") & (c.p_seq >= cut)] += \
        "; IHC present and sequence favours detection, so abundance or the IHC call is the likelier cause"
    reason[tis & (c.ihc == "present") & (c.p_seq < cut)] += \
        "; IHC present, p_seq below this tissue's cut-off"
    reason[tis & (c.ihc == "absent")] += "; IHC absent in this tissue"
    wt = ns & (c.reference == "wang2019")
    reason[wt & (c.ihc == "present")] += "; IHC present in this tissue"
    reason[wt & (c.ihc == "absent")] += "; IHC absent in this tissue"
    seen = c.call.isin(["routine", "near_limit", "shared_only"]) & c.handling_contaminant.fillna(False).astype(bool)
    reason[seen] += "; a common handling contaminant (skin or hair), so the detection may not come from the sample"
    reason[ns & (c.seq_class == "inference_limited")] += "; few unique clean peptides"
    reason[window_lock] += "; trypsin gives no peptide in the standard length window"
    c["reason"] = reason
    cols = ["uniprot", "reference", "context", "matrix", "ihc", "n_rep_unique", "n_rep_any",
            "n_rep", "call", "reason"]
    return c[cols]


def rules_table(meta):
    cols = ["reference", "context", "matrix", "source", "accession", "platform", "preparation",
            "unit", "detection_rule", "grouping"]
    r = pd.DataFrame(RULES, columns=cols)
    fluids = [(m.study, m.context_name, m.matrix, CITATION[m.study], m.accession,
               f"{m.instrument}, {m.acquisition}, {m.software}",
               f"{m.workflow}: {m.workflow_detail}; {m.replicate_unit}", unit_of(m.replicate_unit),
               DETECTION[m.data_level],
               "peptides attributed by sequence" if m.data_level == "peptide report" else "protein groups")
              for m in meta.itertuples()]
    gtex = [("gtex", t, "tissue", "GTEx tissue proteome (via blind_ms)", "see blind_ms",
             "TMT, deep fractionation", "normal tissue", "", "measured in the tissue", "gene level")
            for t in ["cerebral_cortex", "colon", "heart", "liver", "lung", "pancreas",
                      "skin", "spleen", "stomach", "testis"]]
    by_seq = "peptides attributed by Ensembl mapping and exact sequence match to reviewed proteins"
    wang = [("wang2019", t, "tissue", "Wang et al. 2019 Mol Syst Biol 15:e8503", "PXD010154 (combined Ensembl search)",
             "Orbitrap, label-free, MaxQuant", "normal tissue, one sample, 36 fractions"
             + ("; tissue inferred from protein content" if t == "bone_marrow" else ""), "",
             "identified by MS/MS in the tissue (match between runs excluded)", by_seq)
            for t in WANG_TISSUES]
    carlyle = [("carlyle2017", f"brain_{t}" + ("_fractionated" if f else ""), "tissue",
                "Carlyle et al. 2017 Nat Neurosci 20:1787", "PXD005445", "Q Exactive Plus, label-free, MaxQuant",
                ("pooled library, 15 high-pH fractions; donors and ages not given" if f
                 else "single shot per adult donor (20 to 41 years)"), "" if f else "donors",
                "identified by MS/MS in the run (match between runs excluded)", by_seq)
               for t in CARLYLE_REGIONS for f in (False, True)]
    r = pd.concat([r, pd.DataFrame(fluids + gtex + wang + carlyle, columns=cols)], ignore_index=True)
    r["seen_routinely"] = "unique evidence in at least half the replicates (one, where there is one)"
    r["licence"] = np.where(r.accession.str.startswith("PXD"), "CC0 (PRIDE)", "see source")
    r["validated"] = r.matrix.isin(["csf", "plasma"])
    return r


def build_consensus(fl, meta, universe):

    s = (fl.groupby(["matrix", "workflow", "reference", "uniprot"])
           .agg(routine=("routine", "any"), seen=("n_rep_any", "max")).reset_index())
    s["seen"] = s.seen > 0
    st = (meta.assign(reference=meta.study)
              .groupby(["matrix", "workflow", "reference"])
              .agg(depth=("depth", "max"), pooled=("pooled", "any"), matrix_only=("matrix_only", "any"),
                   kit=("kit", "first")).reset_index())
    rows = []
    for (mx, wf), g in st.groupby(["matrix", "workflow"]):
        u = pd.DataFrame({"uniprot": universe})
        h = s[(s.matrix == mx) & (s.workflow == wf)]
        rt = h[h.routine].groupby("uniprot").reference.apply(set)
        sn = h[h.seen].groupby("uniprot").reference.apply(set)
        depth = g.set_index("reference").depth
        u["n_studies"] = len(g)
        u["n_routine"] = u.uniprot.map(rt).map(lambda x: len(x) if isinstance(x, set) else 0)
        u["n_seen"] = u.uniprot.map(sn).map(lambda x: len(x) if isinstance(x, set) else 0)
        u["shallowest_routine"] = u.uniprot.map(rt).map(
            lambda x: int(min(depth[list(x)])) if isinstance(x, set) else np.nan)
        rows.append(u.assign(matrix=mx, workflow=wf, depth_min=int(g.depth.min()), depth_max=int(g.depth.max()),
                             n_pooled=int(g.pooled.sum()), n_matrix_only=int(g.matrix_only.sum()),
                             studies=";".join(sorted(g.reference))))
    c = pd.concat(rows, ignore_index=True)
    k, n = c.n_routine, c.n_studies
    # Jeffreys interval on the share of studies that see the protein routinely
    c["share"] = (k / n).round(3)
    c["share_lo"] = np.where(k == 0, 0, beta.ppf(0.025, k + 0.5, n - k + 0.5)).round(3)
    c["share_hi"] = np.where(k == n, 1, beta.ppf(0.975, k + 0.5, n - k + 0.5)).round(3)
    cols = ["uniprot", "matrix", "workflow", "n_studies", "n_routine", "n_seen", "share", "share_lo", "share_hi",
            "shallowest_routine", "depth_min", "depth_max", "n_pooled", "n_matrix_only", "studies"]
    return c[cols]


def main(detectr_root, blindms_root, ref_dir=None, out_dir=None):
    detectr_root = Path(detectr_root)
    ref_dir = Path(ref_dir or detectr_root / "data-raw" / "out")
    out_dir = Path(out_dir or ref_dir)
    T = load_tables(detectr_root, blindms_root, ref_dir)
    prot = build_protein(T)
    raw = build_context(T)
    units = {**UNIT, **{m.study: unit_of(m.replicate_unit) for m in T["meta"].itertuples()}}
    ctx = assign_calls(raw, prot, T["ladder"], units)
    rules = rules_table(T["meta"])
    cons = build_consensus(T["fluids"], T["meta"], sorted(prot.uniprot))
    out_dir.mkdir(parents=True, exist_ok=True)
    prot.to_csv(out_dir / "detect_protein.tsv", sep="\t", index=False)
    ctx.to_csv(out_dir / "detect_context.tsv", sep="\t", index=False)
    rules.to_csv(out_dir / "detect_rules.tsv", sep="\t", index=False)
    cons.to_csv(out_dir / "detect_consensus.tsv", sep="\t", index=False)

    L = ["DETECT TABLES", "",
         f"detect_protein   rows {len(prot):,}  "
         + "  ".join(f"{k} {v:,}" for k, v in prot.seq_class.value_counts().items()),
         f"detect_context   rows {len(ctx):,}  proteins {ctx.uniprot.nunique():,}  "
         f"contexts {ctx.groupby(['reference', 'context']).ngroups}",
         f"detect_consensus rows {len(cons):,}  fluid and workflow pairs {cons.groupby(['matrix', 'workflow']).ngroups}",
         f"detect_rules     rows {len(rules)}", "",
         "consensus, studies per workflow and proteins routine in all, some, none of them:"]
    for (mx, wf), d in cons.groupby(["matrix", "workflow"]):
        L.append(f"  {mx:6s} {wf:40s} studies {d.n_studies.iloc[0]}  depth {d.depth_min.iloc[0]}-{d.depth_max.iloc[0]}  "
                 f"all {int((d.n_routine == d.n_studies).sum()):5,}  some {int(d.n_routine.between(1, d.n_studies.iloc[0] - 1).sum()):5,}  "
                 f"none {int((d.n_routine == 0).sum()):6,}")
    L += ["", "consensus spot checks (studies routine of studies):"]
    for acc, gname in [("P47972", "NPTX2"), ("P14136", "GFAP"), ("P07196", "NEFL"), ("P05231", "IL6")]:
        d = cons[(cons.uniprot == acc) & cons.workflow.isin(["neat", "immunodepletion (Top14)", "nanoparticle (Proteograph XT)"])]
        L.append(f"  {gname:6s} " + "  ".join(f"{r.matrix} {r.workflow}: {r.n_routine}/{r.n_studies}" for r in d.itertuples()))
    L += ["",
         "checks:",
         f"  one call per row: {ctx.call.notna().all() and ctx.duplicated(['uniprot', 'reference', 'context']).sum() == 0}",
         f"  rule rows match contexts: "
         f"{set(map(tuple, rules[['reference', 'context']].values)) == set(map(tuple, ctx[['reference', 'context']].drop_duplicates().values))}",
         "", "calls by context:"]
    order = ["routine", "near_limit", "shared_only", "not_seen", "unattributable"]
    tab = pd.crosstab([ctx.reference, ctx.context], ctx.call).reindex(columns=order, fill_value=0)
    tab["n"] = tab.sum(axis=1)
    L += ["  " + line for line in tab.to_string().splitlines()]

    L += ["", "reproduces the loaders (detected = unique in at least half the replicates):"]
    ms_refs = set(T["meta"].study) | set(TISSUE_REFS)
    for (ref, cx), d in ctx[ctx.reference.isin(ms_refs)].groupby(["reference", "context"]):
        det = d.n_rep_unique >= np.ceil(d.n_rep / 2)
        L.append(f"  {ref:12s} {cx:36s} detected {int(det.sum()):6,}  of which unattributable "
                 f"{int((det & (d.call == 'unattributable')).sum()):3,}")
    hc = prot[prot.handling_contaminant]
    L += ["", f"handling contaminants flagged: {len(hc)} proteins ({', '.join(hc.gene.astype(str).head(12))}, ...)"]

    L += ["", "GTEx not_seen with IHC present, split by the tissue cut-off:"]
    gt = ctx[(ctx.reference == "gtex") & (ctx.call == "not_seen") & (ctx.ihc == "present")]
    above = gt.reason.str.contains("favours detection").groupby(gt.context).sum()
    L += [f"  {t:16s} not seen {n:5,}  above cut-off {int(above.get(t, 0)):5,}"
          for t, n in gt.groupby("context").size().items()]

    gm = ctx[(ctx.reference == "gtex") & (ctx.n_rep_unique == 1) & (ctx.call != "unattributable")]
    low = gm.call == "near_limit"
    L += ["", f"GTEx measured rows {len(gm):,}, near limit by TMT value below {TMT_LOW:g} log2 "
              f"against the reference pool {int(low.sum()):,} ({low.mean():.1%})",
          "  share near limit by IHC call: " + "  ".join(
              f"{k} {d.call.eq('near_limit').mean():.1%}" for k, d in gm.groupby("ihc") if len(d) > 100)]
    tb = raw[(raw.reference == "gtex") & raw.tmt_level.notna()]
    L += ["  threshold sweep, share of measured rows that would be near limit (IHC present / absent): "
          + "  ".join(f"{t:g}: {(tb[tb.ihc == 'present'].tmt_level < t).mean():.1%} / "
                      f"{(tb[tb.ihc == 'absent'].tmt_level < t).mean():.1%}" for t in (-2, -3, -4, -5))]

    lk = prot[prot.seq_class == "inference_locked"]
    nosh = lk.n_shared_genes.fillna(0) == 0
    L += ["", f"inference_locked {len(lk):,}: every peptide shared {int((~nosh).sum()):,}, "
              f"no peptide in the window {int(nosh.sum()):,} (these take their call from the reference)"]
    wl = ctx[ctx.uniprot.isin(lk[nosh].uniprot)]
    L += ["  no-peptide proteins, calls by reference: " + "  ".join(
        f"{r}: " + ", ".join(f"{k} {v}" for k, v in d.call.value_counts().items())
        for r, d in wl.groupby("reference"))]

    locked = lk[(~nosh) & (lk.pe == 1)].uniprot.head(1).tolist()
    pe2 = prot[prot.pe == 2].uniprot.head(1).tolist()
    spot = {**SPOT, **{a: "locked PE1" for a in locked}, **{a: "PE2" for a in pe2},
            "P04280": "no-peptide locked"}
    L += ["", "spot checks (context: call):"]
    for acc, lab in spot.items():
        s = ctx[ctx.uniprot == acc]
        gname = prot.loc[prot.uniprot == acc, "gene"].iloc[0] if (prot.uniprot == acc).any() else ""
        L.append(f"  {lab} {gname} {acc}")
        L.append("    " + "  ".join(f"{x.context}:{x.call}" for x in s.itertuples()))
    text = "\n".join(L)
    (out_dir / "detect_tables.txt").write_text(text)
    print(text)
    return prot, ctx, rules


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    main(root, root.parent / "blind_ms")
