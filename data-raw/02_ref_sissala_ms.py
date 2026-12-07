"""
Reference loader: Sissala et al. 2025, Communications Chemistry 8:327
(PXD061144). Plasma depleted of high-abundance proteins
"""
from pathlib import Path
import pandas as pd

Q = 0.01
CONTEXT = "plasma_depleted_hirief_tmt"


def reviewed_set(blindms_root):
    u = pd.read_csv(Path(blindms_root) / "data" / "uniprot_human.tsv",
                    sep="\t", usecols=["Entry"])
    return set(u["Entry"])


def main(detectr_root, blindms_root, out_path):
    reviewed = reviewed_set(blindms_root)
    p = pd.read_csv(Path(detectr_root) / "data" / "Sissala" / "proteins_table.txt",
                    sep="\t").copy()
    sets = [c[:-len("_q.value")] for c in p.columns if c.endswith("_q.value")]

    acc = p["Proteins.in.group"].astype(str).str.split(",").map(
        lambda xs: sorted({x.split("|")[1].split("-")[0]
                           for x in xs if x.startswith("sp|")} & reviewed))
    lead = p["Protein.ID"].astype(str).str.split("|").str[1].str.split("-").str[0]
    p["acc"], p["n_rev"] = acc, acc.map(len)
    p["lead"] = lead.where(lead.isin(reviewed))
    n_unrev = int((p.n_rev == 0).sum())

    long = []
    for s in sets:
        det = p[f"{s}_q.value"] < Q
        has_unique = p[f"{s}_Unique.peptide.count"].fillna(0) >= 1
        x = pd.DataFrame({"acc": p["acc"], "lead": p["lead"], "det": det,
                          "has_unique": has_unique, "set": s})
        long.append(x[x.det])
    g = pd.concat(long).explode("acc").dropna(subset=["acc"])
    g["uniq"] = (g.acc == g.lead) & g.has_unique
    per = g.groupby(["acc", "set"])["uniq"].any().reset_index()
    out = (per.groupby("acc")
              .agg(n_rep_any=("set", "nunique"), n_rep_unique=("uniq", "sum"))
              .reset_index().rename(columns={"acc": "uniprot"}))
    out["n_rep"] = len(sets)
    out["shared_only"] = out.n_rep_unique == 0
    out.insert(1, "reference", "sissala2025")
    out.insert(2, "context", CONTEXT)

    print(f"{CONTEXT}  sets {len(sets)}  groups {len(p)}  unreviewed-only {n_unrev}  "
          f"accessions any {len(out)}  unique in >=1 set {(out.n_rep_unique > 0).sum()}  "
          f"unique in all sets {(out.n_rep_unique == out.n_rep).sum()}  "
          f"shared only {out.shared_only.sum()}")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, sep="\t", index=False)
    return out


root = Path(__file__).resolve().parents[1]
main(root, root.parent / "blind_ms", root / "data-raw" / "out" / "ref_sissala_ms.tsv")
