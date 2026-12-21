"""
Peptide-level detection calls from a MaxQuant txt folder (Wang and
Carlyle loaders).
"""
from pathlib import Path
import ahocorasick
import pandas as pd


def _cols(path):
    return pd.read_csv(path, sep="\t", nrows=0).columns


def passing_groups(txt, human_prefix):
    path = Path(txt) / "proteinGroups.txt"
    cols = _cols(path)
    use = ["id", "Protein IDs", "Reverse", "Potential contaminant", "Only identified by site"]
    g = pd.read_csv(path, sep="\t", usecols=[cols.get_loc(c) for c in use], low_memory=False)
    g = g[g["Reverse"].ne("+") & g["Only identified by site"].ne("+")]
    # MaxQuant's contaminant list holds some human proteins (albumin, keratins), which flags
    # the real human group too: drop only groups with no human entry
    g = g[g["Potential contaminant"].ne("+") | g["Protein IDs"].str.contains(human_prefix, na=False)]
    return set(g["id"].astype(str)), len(g)


def reviewed_sequences(blindms_root):
    u = pd.read_csv(Path(blindms_root) / "data" / "uniprot_human.tsv", sep="\t", usecols=["Entry", "Sequence"])
    return dict(zip(u["Entry"], u["Sequence"]))


def sequence_hits(peptides, seqs):
    """Reviewed accessions whose sequence contains each peptide, I and L treated as equal."""
    auto = ahocorasick.Automaton()
    for i, pep in enumerate(peptides):
        k = pep.replace("I", "L")
        if k not in auto:
            auto.add_word(k, k)
    auto.make_automaton()
    hits = {}
    for acc, seq in seqs.items():
        for _, k in auto.iter(str(seq).replace("I", "L")):
            hits.setdefault(k, set()).add(acc)
    return [hits.get(p.replace("I", "L"), set()) for p in peptides]


def peptide_calls(txt, experiments, human_prefix, by_id, seqs):
    """
    Returns (calls, stats). calls: one row per experiment x reviewed accession seen by
    MS/MS there, with columns experiment, uniprot, unique (bool).
    by_id maps an Ensembl ID without version (ENSP or ENST) to a set of accessions.
    seqs maps each reviewed accession to its canonical sequence.
    """
    path = Path(txt) / "peptides.txt"
    cols = _cols(path)
    use = ["Sequence", "Proteins", "Protein group IDs", "Reverse"] + [f"Identification type {e}" for e in experiments]
    p = pd.read_csv(path, sep="\t", usecols=[cols.get_loc(c) for c in use], low_memory=False)
    ok, n_groups = passing_groups(txt, human_prefix)
    p = p[p["Reverse"].ne("+")]
    p = p[p["Protein group IDs"].astype(str).str.split(";").map(lambda ids: any(i in ok for i in ids))]
    reviewed = set(seqs)
    by_ens = p["Proteins"].fillna("").map(
        lambda s: set().union(*(by_id.get(x.split(".")[0].split("_")[0], set())
                                for x in s.split(";") if x.startswith(human_prefix))) & reviewed)
    # match by sequence too: about 1,000 reviewed proteins (IGKC, MUC2, C1QB) have no Ensembl xref
    by_seq = sequence_hits(p["Sequence"].tolist(), seqs)
    acc = [sorted(a | b) for a, b in zip(by_ens, by_seq)]
    p = p.assign(acc=acc, n_rev=[len(a) for a in acc])
    stats = dict(groups=n_groups, peptides=len(p), mapped=(p.n_rev > 0).mean(), unique=(p.n_rev == 1).mean(),
                 seq_only=sum(1 for a, b in zip(by_ens, by_seq) if b and not a) / len(p))
    x = p[p.n_rev > 0].explode("acc")
    rows = []
    for e in experiments:
        seen = x[f"Identification type {e}"].eq("By MS/MS")
        matched = x[f"Identification type {e}"].eq("By matching")
        t = (pd.DataFrame({"uniprot": x.acc, "seen": seen, "unique": seen & (x.n_rev == 1), "matched": matched})
               .groupby("uniprot")[["seen", "unique", "matched"]].any())
        t = t.assign(experiment=e).reset_index()
        rows.append(t)
    calls = pd.concat(rows, ignore_index=True)
    return calls, stats
