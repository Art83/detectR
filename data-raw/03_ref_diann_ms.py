"""
Reference loader for studies searched with DIA-NN. One
output per study, out/ref_<reference>_ms.tsv, in the usual reference format plus a
group column. Case-control studies get one context per group; studies of one group
get one context per workflow.

CSF:
  borras2026  Borràs et al. 2026, J Proteomics 324:105575 (PXD055853). One pool of four
              donors, neat and ENRICH-iST at 50, 150, 500 µl, Eclipse and Astral 30 and 60 SPD.
  scalia2025  Scalia et al. 2025, Mol Cell Proteomics 24:101025 (PXD063058). Orbitrap
              Astral, FASP.
  mun2023     Mun et al. 2023, Proteomics 23:e2200507 (PXD035249). timsTOF Pro,
  nielsen2025 Nielsen et al. 2025, Nat Commun 16:9322 (PXD067474). Orbitrap Exploris
              480, PreOmics.
Plasma:
  monneuse2026        PXD070072. Orbitrap Astral, 48 samples per day, five workflows.
  roger2025           Roger et al. 2025, J Proteomics 321:105519 (PXD063673). timsTOF HT,
                      50 controls, neat and Seer.
  roger2025_methods   same paper, healthy plasma by neat, EnrichPlus, MagNet and Seer.
  bizzarri2025        Bizzarri et al. 2025, Immun Ageing 22:34 (PXD057946). timsTOF HT, neat.
  nielsen2025_plasma  PXD067583, plasma from the Nielsen cohort, neat.
"""
import sys
from pathlib import Path
import pandas as pd

from diann import read_report, run_calls, context_table
from maxquant import reviewed_sequences


def frame(runs, group, workflow=None):
    out = pd.DataFrame({"group": pd.Series(group, index=runs.index).values}, index=runs.values)
    if workflow is not None:
        out["workflow"] = pd.Series(workflow, index=runs.index).values
    return out


BORRAS_INSTRUMENT = {"Eclipse": "eclipse", "Astral-30SPD": "astral30", "Astral-60SPD": "astral60"}


def borras_runs(data, runs):
    m = pd.read_csv(data / "READ_ME.csv")
    m.columns = ["run", "volume_ul", "prep", "acquisition"]
    prep = m.prep.map({"iST-BCT": "neat", "ENRICH-IST": "enrich"})
    m["workflow"] = prep.where(prep == "neat", prep + m.volume_ul.astype(int).astype(str)) + "_" + \
        m.acquisition.map(BORRAS_INSTRUMENT)
    wf = runs.map(m.set_index("run").workflow)
    return frame(runs, wf.notna().map({True: "pool", False: None}), wf)


def scalia_runs(data, runs):
    leg = pd.read_excel(data / "legend_140_samples_Astral.xlsx").iloc[:, :3]
    leg.columns = ["number", "sample", "group"]
    if leg.number.duplicated().any():
        raise ValueError("run numbers repeat in the legend")
    group = leg.set_index("number").group.map({"ct": "control", "tau_n": "ad_tau_neg", "tau_p": "ad_tau_pos"})
    return frame(runs, runs.str.extract(r"^(\d+)_")[0].astype(float).map(group))


def mun_runs(data, runs):
    return frame(runs, runs.str.extract(r"^(AD|Control)_")[0].map({"AD": "ad", "Control": "control"}))


def _sdrf(data, part):
    sd = pd.read_csv(next(data.glob("*sdrf.tsv")), sep="\t")
    sd = sd[sd["characteristics[organism part]"].eq(part)]
    sd.index = sd["comment[data file]"].str.replace(r"\.raw$", "", regex=True)
    return sd


def nielsen_runs(data, runs):
    sd = _sdrf(data, "cerebrospinal fluid")
    group = sd["characteristics[disease]"].map(
        {"normal": "control", "Lyme disease": "lyme", "viral meningitis": "viral_meningitis"})
    return frame(runs, runs.map(group))


def nielsen_plasma_runs(data, runs):
    sd = _sdrf(data, "blood plasma")
    study = sd.index[sd["characteristics[sample type]"].eq("study sample")]
    return frame(runs, runs.isin(study).map({True: "unknown", False: None}))


def monneuse_runs(data, runs):
    return frame(runs, runs.str.contains(r"[-_]P\d{3}[-_]").map({True: "unknown", False: None}))


def roger_runs(data, runs):
    wf = runs.str.extract(r"Cohorte-PL_(Neat|Seer)_")[0].str.lower()
    return frame(runs, wf.notna().map({True: "control", False: None}), wf)


ROGER_METHODS = {r"_Plasma_Sains_": "neat", r"_EnrichPlus_": "enrichplus", r"_Mag-Net_": "magnet",
                 r"_SEER_.*_Pool-NP_PL_": "seer"}


def roger_methods_runs(data, runs):
    wf = pd.Series(None, index=runs.index, dtype=object)
    for rx, name in ROGER_METHODS.items():
        wf[runs.str.contains(rx)] = name
    return frame(runs, wf.notna().map({True: "healthy", False: None}), wf)


def bizzarri_runs(data, runs):
    return frame(runs, runs.str.contains(r"_S\d{3}_").map({True: "population", False: None}))


# files: report -> workflow (None when the run mapping gives it, or there is one workflow)
# by_group: one context per group (case-control); otherwise one per workflow
STUDIES = {
    "borras2026": dict(folder="Borras2026", matrix="csf", by_group=False, runs=borras_runs,
                       files={f: None for f in [
                           "2023MK008_001-003_report.tsv", "2023MK008_004-006_report.tsv",
                           "2023MK008_007-009_report.tsv", "2023MK008_010-012_report.tsv",
                           "Astral_CSF_01-03report.tsv", "Astral_CSF_04-06report.tsv",
                           "Astral_CSF_07-09report.tsv", "Astral_CSF_10-12report.tsv",
                           "Astral_CSF60_01-03report.tsv", "Astral_CSF60_04-06report.tsv",
                           "Astral_CSF60_07-09report.tsv", "Astral_CSF60_10-12report.tsv"]}),
    "scalia2025": dict(folder="Scalia2025", matrix="csf", by_group=True, runs=scalia_runs,
                       files={"report_Alzheimer_Astral.tsv": None}),
    "mun2023": dict(folder="Mun_CSF", matrix="csf", by_group=True, runs=mun_runs,
                    files={"DIANN_AD_Control_MBR.tsv": None}),
    "nielsen2025": dict(folder="Nielsen_CSF", matrix="csf", by_group=True, runs=nielsen_runs,
                        files={"report.parquet": None}),
    "monneuse2026": dict(folder="Monneuse2026", matrix="plasma", by_group=False, runs=monneuse_runs,
                         files={f"Astral_48SPD_{k}_quant_results_diann_report.tsv": v for k, v in
                                [("Neat", "neat"), ("T14", "top14"), ("Enrich", "enrich"),
                                 ("PCA-N", "pcan"), ("SEER_NPmix", "seer")]}),
    "roger2025": dict(folder="Roger_plasma", matrix="plasma", by_group=False, runs=roger_runs,
                      files={"report_50_ctrl_neat_seer.tsv": None}),
    "roger2025_methods": dict(folder="Roger_plasma", matrix="plasma", by_group=False, runs=roger_methods_runs,
                              files={"report_neat_EnrichPlus_MagNet_Seer_EV_Platelet.tsv": None}),
    "bizzarri2025": dict(folder="Bizzarri_plasma", matrix="plasma", by_group=False, runs=bizzarri_runs,
                         files={"DIA-NN_report.tsv": "neat"}),
    "nielsen2025_plasma": dict(folder="Nielsen_plasma", matrix="plasma", by_group=False,
                               runs=nielsen_plasma_runs, files={"diannreport.parquet": "neat"}),
}


def load(ref, detectr_root, seqs, out_dir):
    s = STUDIES[ref]
    data = Path(detectr_root) / "data" / s["folder"]
    parts, metas = [], []
    for f, wf in s["files"].items():
        d = read_report(data / f)
        m = s["runs"](data, pd.Series(sorted(d.Run.unique())))
        if "workflow" not in m:
            m["workflow"] = wf
        parts.append(d)
        metas.append(m)
    d = pd.concat(parts, ignore_index=True)
    allm = pd.concat(metas)
    if allm.index.duplicated().any():
        raise ValueError("the same run appears in two reports")
    meta = allm.dropna(subset=["group"]).copy()
    meta["context"] = s["matrix"] + (("_" + meta.workflow) if meta.workflow.notna().all() else "")
    if s["by_group"]:
        meta["context"] = meta.context + "_" + meta.group
    dropped = allm.index[~allm.index.isin(meta.index)]
    calls, st = run_calls(d[d.Run.isin(meta.index)], seqs)
    out = context_table(calls, meta)

    print(f"\n{ref}: runs in report {len(allm)}, without a group (pools, QC, blanks, other preparations) "
          f"{len(dropped)}" + (f", e.g. {', '.join(dropped[:2])}" if len(dropped) else ""))
    print(f"  peptides {st['peptides']:,}  mapped to a reviewed protein {st['mapped']:.1%}  to exactly one {st['unique']:.1%}")
    per_run = calls[calls.unique].groupby("Run").size()
    for ctx, o in out.groupby("context"):
        n = o.n_rep.iloc[0]
        r = per_run.reindex(meta.index[meta.context == ctx]).fillna(0)
        print(f"  {ctx:26s} runs {n:4d}  unique per run median {r.median():6.0f} [{r.min():.0f}, {r.max():.0f}]  "
              f"accessions any {len(o):5,}  unique in >=half {(o.n_rep_unique >= -(-n // 2)).sum():5,}  "
              f"unique in all {(o.n_rep_unique == n).sum():5,}  shared only {o.shared_only.sum():4,}")

    res = out[["uniprot", "context", "group", "n_rep_any", "n_rep_unique", "n_rep", "shared_only"]].copy()
    res.insert(1, "reference", ref)
    path = Path(out_dir) / f"ref_{ref}_ms.tsv"
    path.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(path, sep="\t", index=False)
    print(f"  wrote rows {len(res):,}  accessions {res.uniprot.nunique():,}")
    return res


def main(detectr_root, blindms_root, out_dir, refs=None):
    seqs = reviewed_sequences(blindms_root)
    for ref in refs or STUDIES:
        load(ref, detectr_root, seqs, out_dir)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    main(root, root.parent / "blind_ms", root / "data-raw" / "out", sys.argv[1:] or None)
