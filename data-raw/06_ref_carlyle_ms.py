"""
Reference loader: Carlyle et al. 2017, Nat Neurosci 20:1787 (
PRIDE PXD005445). Seven regions of postmortem human brain, label-free, Q Exactive Plus,
MaxQuant searched against GENCODE v21. Two kinds of experiment per region:
  single shot   one run per donor and region (experiment HSBxxx_<REGION>); we keep
                adult donors (age >= 18 years, from the sdrf) as replicates
  fractionated  a pooled library per region in 15 high-pH fractions (experiment
                <REGION>); one observation, donor and age composition not given
"""
from pathlib import Path
import pandas as pd

from maxquant import peptide_calls, reviewed_sequences
from uniprot_map import ensembl_map, lookup

REFERENCE = "carlyle2017"
ADULT_DAYS = 18 * 365
REGION = {  # experiment suffix -> context label, sdrf anatomical cluster
    "AMY": ("brain_amygdala", "amygdala"),
    "CBC": ("brain_cerebellar_cortex", "cerebellar cortex"),
    "DFC": ("brain_dlpfc", "dorsolateral prefrontal cortex"),
    "HIP": ("brain_hippocampus", "hippocampal formation"),
    "MD": ("brain_md_thalamus", "medial dorsal nucleus of thalamus"),
    "STR": ("brain_striatum", "striatum"),
    "V1C": ("brain_v1_cortex", "primary visual cortex"),
}


def adult_donors(folder):
    s = pd.read_csv(folder / "sdrf.tsv", sep="\t")
    s = s[s["comment[fractionation method]"].eq("no fractionation")]
    s = s.assign(age_days=pd.to_numeric(s["characteristics[age]"].str.rstrip("D"), errors="coerce"),
                 donor=s["characteristics[individual]"])
    return s.loc[s.age_days >= ADULT_DAYS].groupby("donor").age_days.first()


def main(detectr_root, blindms_root, out_path):
    # detection is judged per peptide against reviewed proteins (maxquant.py), because
    # MaxQuant splits a gene's GENCODE isoforms across groups and its per-group unique
    # count then misses peptides unique to one gene
    folder = Path(detectr_root) / "data" / "Carlyle"
    adults = adult_donors(folder)
    cols = pd.read_csv(folder / "proteinGroups.txt", sep="\t", nrows=0).columns
    have = {c[len("Identification type "):] for c in cols if c.startswith("Identification type ")}
    plan = {}
    for code, (ctx, _) in REGION.items():
        plan[ctx] = [f"{d}_{code}" for d in adults.index if f"{d}_{code}" in have]
        plan[ctx + "_fractionated"] = [code] if code in have else []
    exps = sorted({e for v in plan.values() for e in v})
    calls, st = peptide_calls(folder, exps, "ENST", lookup(ensembl_map(detectr_root), "enst"),
                              reviewed_sequences(blindms_root))
    print(f"adult donors {len(adults)} (ages {', '.join(f'{a / 365:.0f}' for a in sorted(adults))} years)")
    print(f"protein groups after filters {st['groups']:,}  peptides in them {st['peptides']:,}  "
          f"mapped to a reviewed protein {st['mapped']:.1%}  to exactly one {st['unique']:.1%}  "
          f"by sequence alone {st['seq_only']:.1%}")
    rows = []
    for ctx, e in plan.items():
        if not e:
            print(f"{ctx:36s} no experiments, skipped")
            continue
        c = calls[calls.experiment.isin(e)]
        c = (c.groupby("uniprot").agg(n_rep_any=("seen", "sum"), n_rep_unique=("unique", "sum"))
              .astype(int).reset_index())
        c = c[c.n_rep_any > 0]
        c["context"], c["n_rep"] = ctx, len(e)
        c["shared_only"] = c.n_rep_unique == 0
        rows.append(c)
        half = (c.n_rep_unique >= -(-len(e) // 2)).sum()
        print(f"{ctx:36s} reps {len(e)}  accessions any {len(c):6,}  unique in >=1 {(c.n_rep_unique > 0).sum():6,}  "
              f"unique in >=half {half:6,}  shared only {c.shared_only.sum():4,}")
    res = pd.concat(rows, ignore_index=True)[["uniprot", "context", "n_rep_any", "n_rep_unique", "n_rep", "shared_only"]]
    res.insert(1, "reference", REFERENCE)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_path, sep="\t", index=False)
    print(f"\nwrote rows {len(res):,}  accessions {res.uniprot.nunique():,}")
    return res


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    main(root, root.parent / "blind_ms", root / "data-raw" / "out" / "ref_carlyle_ms.tsv")
