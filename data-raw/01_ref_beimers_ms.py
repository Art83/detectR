"""
Reference #1: Beimers et al. 2025, J Proteome Res 24(6):3074-3087
(PRIDE PXD060573). Experiment1 = the method comparison: plasma,
five MS workflows, five preparation replicates each, Spectronaut
directDIA reports.

Detection rules:
  run level     precursor EG.Qvalue < 0.01 and protein group run-wise q < 0.01
  replicate     re-injections (run name with a trailing timestamp) are dropped;
                Seer replicate = union of its NPA and NPB runs
  attribution   a group is mapped to the reviewed accessions it contains
    unique  exactly one reviewed accession and >= 1 proteotypic
                          precursor passing the run-level rule
    any     the accession is in a detected group (shared or not)
    shared_only   detected in some replicate, but never uniquely
"""
from pathlib import Path
import re
import pandas as pd

Q = 0.01
WORKFLOWS = {            # file tag -> context label
    "neat": "plasma_neat",
    "acidt": "plasma_acid_depleted",
    "magnet": "plasma_magnet",
    "preomics": "plasma_enrichplus",
    "seer": "plasma_seer_xt",
}
COLS = ["R.FileName", "PG.ProteinAccessions", "PG.QValue (Run-Wise)",
        "PEP.IsProteotypic", "EG.Qvalue"]
REINJECTION = re.compile(r"_\d{14}$")


def reviewed_set(blindms_root):
    u = pd.read_csv(Path(blindms_root) / "data" / "uniprot_human.tsv",
                    sep="\t", usecols=["Entry"])
    return set(u["Entry"])


def replicate_of(run):
    # 20240912_WFB_exp01_seer_3_NPA -> 3 ; 20240912_WFB_exp01_neat_2_0 -> 2
    return int(run.split("_exp01_")[1].split("_")[1])


def load_workflow(path, reviewed):
    d = pd.read_csv(path, sep="\t", usecols=COLS)
    d = d[~d["R.FileName"].str.contains(REINJECTION)]
    d = d[(d["EG.Qvalue"] < Q) & (d["PG.QValue (Run-Wise)"] < Q)]
    d["rep"] = d["R.FileName"].map(replicate_of)

    g = (d.groupby(["PG.ProteinAccessions", "rep"])["PEP.IsProteotypic"]
           .any().rename("proteotypic").reset_index())
    acc = g["PG.ProteinAccessions"].str.split(";").map(
        lambda xs: sorted({x.split("-")[0] for x in xs} & reviewed))
    g["n_rev"] = acc.map(len)
    g["acc"] = acc
    n_groups = g["PG.ProteinAccessions"].nunique()
    n_unreviewed = g.loc[g.n_rev == 0, "PG.ProteinAccessions"].nunique()

    g = g[g.n_rev > 0].explode("acc")
    g["unique"] = (g.n_rev == 1) & g.proteotypic
    per = g.groupby(["acc", "rep"])["unique"].any().reset_index()
    out = (per.groupby("acc")
              .agg(n_rep_any=("rep", "nunique"),
                   n_rep_unique=("unique", "sum"))
              .reset_index().rename(columns={"acc": "uniprot"}))
    out["n_rep"] = d["rep"].nunique()
    out["shared_only"] = out.n_rep_unique == 0
    return out, n_groups, n_unreviewed, d["R.FileName"].nunique()


def main(detectr_root, blindms_root, out_path):
    reviewed = reviewed_set(blindms_root)
    data = Path(detectr_root) / "data" / "Breimer"
    rows = []
    for tag, context in WORKFLOWS.items():
        f = next(data.glob(f"*Experiment1_{tag}_dDIA_Report_WFB_Report.tsv"))
        out, n_g, n_unrev, n_runs = load_workflow(f, reviewed)
        out.insert(1, "context", context)
        rows.append(out)
        print(f"{context:22s} runs {n_runs:2d}  reps {out.n_rep.iloc[0]}  "
              f"groups {n_g:5d}  unreviewed-only {n_unrev:3d}  "
              f"accessions any {len(out):5d}  unique in >=1 rep "
              f"{(out.n_rep_unique > 0).sum():5d}  unique in all reps "
              f"{(out.n_rep_unique == out.n_rep).sum():5d}  "
              f"shared only {out.shared_only.sum():4d}")
    res = pd.concat(rows, ignore_index=True)
    res.insert(1, "reference", "beimers2025")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_path, sep="\t", index=False)
    return res


root = Path(__file__).resolve().parents[1]
main(root, root.parent / "blind_ms", root / "data-raw" / "out" / "ref_beimers_ms.tsv")
