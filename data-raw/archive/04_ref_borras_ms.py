"""
Reference loader: Borràs et al. 2026, J Proteomics 324:105575 (PRIDE
PXD055853). One CSF pool from four healthy individuals, prepared neat (PreOmics
iST-BCT) and with PreOmics ENRICH-iST at 50, 150 and 500 µl of starting CSF, each
in triplicate, and acquired on an Orbitrap Eclipse and on an Orbitrap Astral at 30
and 60 samples per day. DIA-NN reports, one per triplicate.

"""
from pathlib import Path
import pandas as pd

Q = 0.01
REFERENCE = "borras2026"
INSTRUMENT = {"Eclipse": "eclipse", "Astral-30SPD": "astral30", "Astral-60SPD": "astral60"}
COLS = ["Run", "Protein.Group", "Q.Value", "PG.Q.Value", "Proteotypic"]


def reviewed_set(blindms_root):
    u = pd.read_csv(Path(blindms_root) / "data" / "uniprot_human.tsv", sep="\t", usecols=["Entry"])
    return set(u["Entry"])


def run_contexts(data):
    m = pd.read_csv(data / "READ_ME.csv")
    m.columns = ["run", "volume_ul", "prep", "acquisition"]
    prep = m.prep.map({"iST-BCT": "neat", "ENRICH-IST": "enrich"})
    vol = m.volume_ul.astype(int).astype(str)
    m["context"] = ("csf_" + prep.where(prep == "neat", prep + vol) + "_" + m.acquisition.map(INSTRUMENT))
    return m.set_index("run")


def load_runs(data, meta):
    parts = []
    for f in sorted(data.glob("*report.tsv")):
        d = pd.read_csv(f, sep="\t", usecols=COLS)
        parts.append(d[(d["Q.Value"] < Q) & (d["PG.Q.Value"] < Q)])
    d = pd.concat(parts, ignore_index=True)
    missing = set(d.Run) - set(meta.index)
    if missing:
        raise ValueError(f"runs not in READ_ME.csv: {sorted(missing)[:5]}")
    d["context"] = d.Run.map(meta.context)
    return d


def summarise(d, reviewed, meta):
    g = (d.groupby(["context", "Protein.Group", "Run"])["Proteotypic"].max()
          .rename("proteotypic").reset_index())
    acc = g["Protein.Group"].str.split(";").map(lambda xs: sorted({x.split("-")[0] for x in xs} & reviewed))
    g["n_rev"] = acc.map(len)
    g["acc"] = acc
    stats = g.groupby("context").agg(groups=("Protein.Group", "nunique"))
    stats["unreviewed_only"] = g[g.n_rev == 0].groupby("context")["Protein.Group"].nunique()
    g = g[g.n_rev > 0].explode("acc")
    g["unique"] = (g.n_rev == 1) & (g.proteotypic == 1)
    per = g.groupby(["context", "acc", "Run"])["unique"].any().reset_index()
    out = (per.groupby(["context", "acc"])
              .agg(n_rep_any=("Run", "nunique"), n_rep_unique=("unique", "sum"))
              .reset_index().rename(columns={"acc": "uniprot"}))
    out["n_rep"] = out.context.map(meta.groupby("context").size())
    out["shared_only"] = out.n_rep_unique == 0
    return out, stats.fillna(0).astype(int)


def main(detectr_root, blindms_root, out_path):
    data = Path(detectr_root) / "data" / "Borras2026"
    meta = run_contexts(data)
    out, stats = summarise(load_runs(data, meta), reviewed_set(blindms_root), meta)
    order = ["neat", "enrich50", "enrich150", "enrich500"]
    for inst in INSTRUMENT.values():
        for p in order:
            c = f"csf_{p}_{inst}"
            o = out[out.context == c]
            print(f"{c:24s} reps {o.n_rep.iloc[0]}  groups {stats.loc[c, 'groups']:5d}  "
                  f"unreviewed-only {stats.loc[c, 'unreviewed_only']:3d}  accessions any {len(o):5d}  "
                  f"unique in >=1 rep {(o.n_rep_unique > 0).sum():5d}  "
                  f"unique in >=half {(o.n_rep_unique >= 2).sum():5d}  "
                  f"unique in all {(o.n_rep_unique == o.n_rep).sum():5d}  shared only {o.shared_only.sum():4d}")
    res = out[["uniprot", "context", "n_rep_any", "n_rep_unique", "n_rep", "shared_only"]].copy()
    res.insert(1, "reference", REFERENCE)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_path, sep="\t", index=False)
    print(f"\nwrote rows {len(res)}  accessions {res.uniprot.nunique()}")
    return res


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    main(root, root.parent / "blind_ms", root / "data-raw" / "out" / "ref_borras_ms.tsv")
