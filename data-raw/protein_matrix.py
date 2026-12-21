"""
Detection calls from protein group matrices, for studies that deposit no peptide-level
report (DIA-NN pg_matrix, Spectronaut protein pivot reports).
"""
import re
from pathlib import Path
import pandas as pd

ID_COLS = ["Protein.Ids", "Protein.Group", "PG.ProteinAccessions", "PG.ProteinGroups"]
IMPUTED_BELOW = 100


def _run_name(col):
    # "[3] name.htrms.PG.Quantity", "D:\\path\\name.raw", "name.mzML" -> name
    c = re.sub(r"^\[\d+\] ", "", col)
    c = re.split(r"\.(htrms|raw|mzML|d|wiff)(\.|$)", c.replace("\\", "/").split("/")[-1])[0]
    return c


def read_matrix(path, kind):
    """Long table: Run, ids (the group's accessions, ';'-separated), detected (bool)."""
    path = Path(path)
    t = pd.read_csv(path, sep="," if path.suffix == ".csv" else "\t", low_memory=False)
    idc = next(c for c in ID_COLS if c in t.columns)
    if kind == "dia_nn":
        runs = [c for c in t.columns if re.search(r"\.(raw|mzML|d|wiff)$", c)]
        det = t[runs].notna()
    elif kind == "spectronaut":
        runs = [c for c in t.columns if c.endswith("PG.Quantity")]
        det = t[runs].notna() & t[runs].astype(str).ne("Filtered")
    elif kind == "imputed":
        runs = [c for c in t.columns if c.endswith("PG.MS1Quantity")]
        det = t[runs].astype(float) > IMPUTED_BELOW
    else:
        raise ValueError(kind)
    det.columns = [_run_name(c) for c in runs]
    det = pd.concat([t[idc].astype(str).rename("ids"), det], axis=1)
    return det.melt(id_vars="ids", var_name="Run", value_name="detected")


def run_calls(long, reviewed):
    """One row per run x reviewed accession detected there, with unique (bool)."""
    g = long[long.detected].copy()
    ids = g.ids.drop_duplicates()
    acc = {s: sorted({x.split("-")[0] for x in re.split(r"[;,]", s)} & reviewed) for s in ids}
    g["acc"] = g.ids.map(acc)
    g["n_rev"] = g.acc.map(len)
    stats = dict(groups=len(ids), mapped=sum(1 for a in acc.values() if a) / len(ids),
                 unique=sum(1 for a in acc.values() if len(a) == 1) / len(ids))
    g = g[g.n_rev > 0].explode("acc")
    calls = (g.assign(unique=g.n_rev == 1).groupby(["Run", "acc"])["unique"].any()
              .reset_index().rename(columns={"acc": "uniprot"}))
    return calls, stats
