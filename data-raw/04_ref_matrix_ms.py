"""
Reference loader for studies that deposit only a protein group matrix. One output per
study, out/ref_<reference>_ms.tsv, in the same format as the DIA-NN loader. Calls are
judged on protein groups, not peptides (protein_matrix.py).

CSF:
  bader_pd    PXD026491. Q Exactive HF-X, PreOmics, Spectronaut. Two cohorts (HBS, LCC)
              pooled. Groups from the PRIDE annotation
  pxd026802   PXD026802, soluble fraction (120k g supernatant). Q Exactive HF-X,
              Spectronaut with imputed values. Groups from the Spectronaut condition setup
  dellar2024  Dellar et al. 2024 (PXD051859). Orbitrap Ascend, DIA-NN. Groups from the
              authors' data key, samples they excluded left out
  pxd044274   PXD044274. Orbitrap Fusion Lumos, DIA-NN. Groups from the authors' labels
Plasma:
  pxd066727   PXD066727. Orbitrap Astral, neat, DIA-NN. 24 healthy people sampled
              about ten times each over a day
"""
import sys
from pathlib import Path
import pandas as pd

from protein_matrix import read_matrix, run_calls
from diann import context_table


def frame(runs, group):
    return pd.DataFrame({"group": pd.Series(group, index=runs.index).values}, index=runs.values)


def bader_runs(data, runs):
    sd = pd.read_csv(next(data.glob("*sdrf.tsv")), sep="\t")
    disease = sd["characteristics[disease]"].map({"normal": "control", "Parkinson disease": "pd"})
    disease.index = sd["comment[data file]"].str.replace(r"\.raw$", "", regex=True)
    exact = runs.map(disease)
    stripped = runs.str.replace(r"_\d{12}$", "", regex=True).map(disease)   # re-acquisitions
    return frame(runs, exact.fillna(stripped))


def pxd026802_runs(data, runs):
    cs = pd.read_csv(next(data.glob("ConditionSetup_Sv*.tsv")), sep="\t")
    cond = cs.set_index(cs["Run Label"].str.replace(r"\.raw$", "", regex=True)).Condition
    cond = cond.map({"HCPD": "control", "IPD": "pd", "PSP": "psp", "MSA": "msa", "DLB": "dlb"})
    return frame(runs, runs.map(cond))


def dellar_runs(data, runs):
    k = pd.read_csv(next(data.glob("*data_key.txt")), sep="\t", usecols=[0, 1, 2, 3])
    k.columns = ["sample", "phenotype", "genotype", "included"]
    k = k[k.included.eq("YES")]
    grp = pd.Series("control", index=k.index)
    grp[k.phenotype.eq("CH") & k.genotype.eq("C9")] = "c9_presymptomatic"
    grp[k.phenotype.eq("ALS")] = "als"
    grp[k.phenotype.eq("FTD")] = "ftd"
    grp.index = k["sample"]
    return frame(runs, runs.str.extract(r"_(plate\d_\d+[A-H])$")[0].map(grp))


def pxd044274_runs(data, runs):
    lab = pd.read_csv(next(data.glob("GROUP_LABELS*.txt")), sep="\t")
    lab = lab.set_index(lab.Sample.str.replace("SMART_tryp_", "")).group
    lab = lab.map({"HC": "control", "ALS": "als", "Mim": "mimic"})
    return frame(runs, runs.str.extract(r"_DIA_([A-H]\d+)$")[0].map(lab))


def pxd066727_runs(data, runs):
    return frame(runs, runs.str.contains(r"_\d+-Dag\d-t\d+$").map({True: "healthy", False: None}))


STUDIES = {
    "bader_pd": dict(folder="Bader_PD", matrix="csf", by_group=True, runs=bader_runs, kind="spectronaut",
                     files=["2020-11-20_CSF_HBS_DIA_Proteins_Qvalue.csv", "2020-11-20_CSF_LCC_DIA_Proteins_Qvalue.csv"]),
    "pxd026802": dict(folder="PXD026802", matrix="csf_soluble", by_group=True, runs=pxd026802_runs, kind="imputed",
                      files=["CSF-Sv_Soluble-frac__Report.tsv"]),
    "dellar2024": dict(folder="Dellar2024", matrix="csf", by_group=True, runs=dellar_runs, kind="dia_nn",
                       files=["report.pg_matrix.tsv"]),
    "pxd044274": dict(folder="PXD044274", matrix="csf", by_group=True, runs=pxd044274_runs, kind="dia_nn",
                      files=["report.pg_matrix.tsv"]),
    "pxd066727": dict(folder="PXD066727", matrix="plasma_neat", by_group=False, runs=pxd066727_runs, kind="dia_nn",
                      files=["report.pg_matrix.tsv"]),
}


def reviewed_set(blindms_root):
    u = pd.read_csv(Path(blindms_root) / "data" / "uniprot_human.tsv", sep="\t", usecols=["Entry"])
    return set(u["Entry"])


def load(ref, detectr_root, reviewed, out_dir):
    s = STUDIES[ref]
    data = Path(detectr_root) / "data" / s["folder"]
    long = pd.concat([read_matrix(data / f, s["kind"]) for f in s["files"]], ignore_index=True)
    runs = pd.Series(sorted(long.Run.unique()))
    meta = s["runs"](data, runs).dropna()
    meta["context"] = s["matrix"] + (("_" + meta.group) if s["by_group"] else "")
    dropped = runs[~runs.isin(meta.index)]
    calls, st = run_calls(long[long.Run.isin(meta.index)], reviewed)
    out = context_table(calls, meta)

    print(f"\n{ref}: runs in matrix {len(runs)}, without a group (pools, QC, excluded) {len(dropped)}"
          + (f", e.g. {', '.join(dropped.head(2))}" if len(dropped) else ""))
    print(f"  protein groups {st['groups']:,}  with a reviewed protein {st['mapped']:.1%}  with exactly one {st['unique']:.1%}")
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
    reviewed = reviewed_set(blindms_root)
    for ref in refs or STUDIES:
        load(ref, detectr_root, reviewed, out_dir)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    main(root, root.parent / "blind_ms", root / "data-raw" / "out", sys.argv[1:] or None)
