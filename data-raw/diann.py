"""
Peptide-level detection calls from DIA-NN main reports (.tsv or .parquet), shared by
the DIA-NN reference loaders.

"""
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq

from maxquant import sequence_hits

Q = 0.01
COLS = ["Run", "Protein.Ids", "Stripped.Sequence", "Q.Value", "PG.Q.Value"]


def _accessions(ids):
    # "sp|P02768|ALBU_HUMAN", "P02768-2" or "P02768", separated by ";"
    out = set()
    for x in str(ids).split(";"):
        x = x.split("|")[1] if "|" in x else x
        out.add(x.split("-")[0])
    return out


def read_report(path, chunk=2_000_000):
    """Distinct (Run, Stripped.Sequence, Protein.Ids) of precursors passing both q-values."""
    path = Path(path)
    keep = lambda d: d[(d["Q.Value"] < Q) & (d["PG.Q.Value"] < Q)][COLS[:3]].drop_duplicates()
    if path.suffix == ".parquet":
        f = pq.ParquetFile(path)
        parts = [keep(b.to_pandas()) for b in f.iter_batches(batch_size=chunk, columns=COLS)]
    else:
        parts = [keep(d) for d in pd.read_csv(path, sep="\t", usecols=COLS, chunksize=chunk)]
    return pd.concat(parts, ignore_index=True).drop_duplicates()


def run_calls(d, seqs):
    """
    One row per run x reviewed accession seen there, with seen (always True) and unique
    (seen through a peptide that maps to this accession alone). Returns (calls, stats).
    """
    reviewed = set(seqs)
    pep = d[["Stripped.Sequence", "Protein.Ids"]].drop_duplicates()
    by_seq = sequence_hits(pep["Stripped.Sequence"].tolist(), seqs)
    by_id = pep["Protein.Ids"].map(lambda s: _accessions(s) & reviewed)
    acc = [sorted(a | b) for a, b in zip(by_seq, by_id)]
    pep = pep.assign(acc=acc, n_rev=[len(a) for a in acc])
    stats = dict(peptides=len(pep), mapped=(pep.n_rev > 0).mean(), unique=(pep.n_rev == 1).mean())
    x = d.merge(pep, on=["Stripped.Sequence", "Protein.Ids"])
    x = x[x.n_rev > 0].explode("acc")
    calls = (x.assign(unique=x.n_rev == 1).groupby(["Run", "acc"])["unique"].any()
              .reset_index().rename(columns={"acc": "uniprot"}))
    return calls, stats


def context_table(calls, runs):
    """
    calls from run_calls; runs: DataFrame indexed by Run with columns context and group.
    One row per context x accession: n_rep_any, n_rep_unique, n_rep, shared_only, group.
    """
    c = calls.merge(runs, left_on="Run", right_index=True)
    out = (c.groupby(["context", "uniprot"])
             .agg(n_rep_any=("Run", "nunique"), n_rep_unique=("unique", "sum"))
             .reset_index())
    out["n_rep"] = out.context.map(runs.groupby("context").size())
    out["shared_only"] = out.n_rep_unique == 0
    out["group"] = out.context.map(runs.groupby("context").group.first())
    return out
