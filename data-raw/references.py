"""
The fluid references detectR v1 rests on: the non-disease contexts of the 16 CSF and
plasma studies listed in study_metadata.tsv, read from the loaders' outputs
(out/ref_<study>_ms.tsv) and joined to their metadata.
"""
from pathlib import Path
import numpy as np
import pandas as pd

# loader outputs whose file name is not ref_<study>_ms.tsv
FILE = {"beimers2025": "ref_beimers_ms.tsv", "sissala2025": "ref_sissala_ms.tsv"}


def metadata(data_raw):
    m = pd.read_csv(Path(data_raw) / "study_metadata.tsv", sep="\t")
    m["context_name"] = m.context.str.split(":").str[1]
    return m


def fluid_contexts(data_raw, meta=None):
    """One row per protein and non-disease context, with the context's metadata."""
    data_raw = Path(data_raw)
    meta = metadata(data_raw) if meta is None else meta
    rows = []
    for study, m in meta.groupby("study"):
        d = pd.read_csv(data_raw / "out" / FILE.get(study, f"ref_{study}_ms.tsv"), sep="\t")
        d = d[d.context.isin(m.context_name)]
        if d.context.nunique() != len(m):
            raise ValueError(f"{study}: contexts in the metadata missing from the loader output")
        rows.append(d.assign(reference=study))
    c = pd.concat(rows, ignore_index=True)
    c["label"] = c.reference + ":" + c.context
    c = c.merge(meta.drop(columns=["study", "context_name"]).rename(columns={"context": "label"}), on="label", how="left")
    c["routine"] = c.n_rep_unique >= np.ceil(c.n_rep / 2)
    c["frac"] = c.n_rep_unique / c.n_rep
    return c
