"""
Reference loader: Wang et al. 2019, Mol Syst Biol 15:e8503 (PRIDE
PXD010154). Normal human tissues, one sample each, fractionated into 36 fractions,
label-free. We use the combined MaxQuant search of all 30 tissues against the
Ensembl GRCh38 proteome

"""
from pathlib import Path
import pandas as pd

from maxquant import peptide_calls, reviewed_sequences
from uniprot_map import ensembl_map, lookup

REFERENCE = "wang2019"
TISSUE = {
    "P010747": "tonsil", "P012502": "liver", "P013114": "spleen", "P013128": "stomach",
    "P013129": "brain", "P013163": "lung", "P013164": "testis", "P013187": "duodenum",
    "P013188": "small_intestine", "P013196": "urinary_bladder", "P013197": "gallbladder",
    "P013198": "esophagus", "P013201": "heart", "P013385": "thyroid", "P013386": "endometrium",
    "P013387": "colon", "P013559": "fallopian_tube", "P013560": "kidney",
    "P013562": "smooth_muscle", "P013674": "bone_marrow", "P013675": "prostate",
    "P013677": "appendix", "P013678": "pancreas", "P013679": "ovary", "P013680": "placenta",
    "P013681": "rectum", "P015159": "adipose", "P015160": "lymph_node",
    "P015161": "salivary_gland", "P015424": "adrenal_gland",
}


def main(detectr_root, blindms_root, out_path):
    # detection is judged per peptide against reviewed proteins (maxquant.py), because
    # MaxQuant splits a gene's Ensembl isoforms across groups and its per-group unique
    # count then misses peptides unique to one gene (all of albumin's, for one)
    txt = Path(detectr_root) / "data" / "Wang2019" / "combined"
    calls, st = peptide_calls(txt, list(TISSUE), "ENSP", lookup(ensembl_map(detectr_root), "ensp"),
                              reviewed_sequences(blindms_root))
    print(f"protein groups after filters {st['groups']:,}  peptides in them {st['peptides']:,}  "
          f"mapped to a reviewed protein {st['mapped']:.1%}  to exactly one {st['unique']:.1%}  "
          f"by sequence alone {st['seq_only']:.1%}")
    rows = []
    for exp, tissue in TISSUE.items():
        c = calls[calls.experiment == exp]
        t = c[c.seen]
        out = pd.DataFrame({"uniprot": t.uniprot.values, "context": tissue, "n_rep_any": 1,
                            "n_rep_unique": t.unique.astype(int).values, "n_rep": 1})
        out["shared_only"] = out.n_rep_unique == 0
        rows.append(out)
        only_matched = int((c.matched & ~c.seen).sum())
        print(f"{tissue:16s} by MS/MS: accessions {len(out):6,}  unique {out.n_rep_unique.sum():6,}  "
              f"shared only {out.shared_only.sum():4,}   by matching only, not counted {only_matched:6,}")
    res = pd.concat(rows, ignore_index=True)
    res.insert(1, "reference", REFERENCE)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_path, sep="\t", index=False)
    print(f"\nwrote rows {len(res):,}  accessions {res.uniprot.nunique():,}")
    return res


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    main(root, root.parent / "blind_ms", root / "data-raw" / "out" / "ref_wang_ms.tsv")
