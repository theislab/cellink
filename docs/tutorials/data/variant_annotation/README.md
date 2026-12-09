# Variant annotations for the burden testing tutorial

`variants_vep_annotated_reduced.txt.gz` holds the VEP 112 (GRCh38) annotations of the variants in the dummy OneK1K
dataset (`cellink.resources.get_dummy_onek1k`), all 190,765 rows, reduced to the columns the burden testing tutorial
uses: `#Uploaded_variation`, `Gene`, `Feature`, `Consequence` and `CADD_RAW`. The `##` header lines record the VEP
command; local paths are replaced by `[PATH]`.

## CADD scores

The `CADD_RAW` column contains CADD v1.7 scores, © University of Washington.

- They are **not covered by the cellink license** (Apache-2.0).
- CADD scores are free for non-commercial use only. Commercial use needs a license from the University of
  Washington, see <https://cadd.gs.washington.edu>.
- If you use them, cite: Schubach M, Maass T, Nazaretyan L, Röner S, Kircher M. CADD v1.7: using protein language
  models, regulatory CNNs and other nucleotide-level scores to improve genome-wide variant predictions. Nucleic Acids
  Res. 2024. doi:10.1093/nar/gkad989
