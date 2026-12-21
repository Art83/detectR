"""
Ensembl to reviewed UniProt mapping, shared by the Wang and Carlyle loaders.
"""
from pathlib import Path
import io
import re
import pandas as pd

URL = ("https://rest.uniprot.org/uniprotkb/stream?query=organism_id:9606%20AND%20reviewed:true"
       "&fields=accession,xref_ensembl_full&format=tsv")
XREF = re.compile(r"(ENST\d+)\.\d+; (ENSP\d+)\.\d+; (ENSG\d+)")


def ensembl_map(detectr_root):
    path = Path(detectr_root) / "data" / "uniprot_ensembl_map.tsv"
    if not path.exists():
        import requests
        r = requests.get(URL, timeout=600)
        r.raise_for_status()
        m = pd.read_csv(io.StringIO(r.text), sep="\t").dropna()
        rows = [(a, t, p, g) for a, x in zip(m.Entry, m.Ensembl) for t, p, g in XREF.findall(x)]
        (pd.DataFrame(rows, columns=["uniprot", "enst", "ensp", "ensg"]).drop_duplicates()
           .to_csv(path, sep="\t", index=False))
        print(f"downloaded UniProt's Ensembl cross-references to {path}")
    return pd.read_csv(path, sep="\t")


def lookup(emap, key):
    """dict: Ensembl ID (no version) -> set of UniProt accessions"""
    return emap.groupby(key).uniprot.apply(set).to_dict()
