# Variant annotations for the burden testing tutorial

This folder holds the annotations of the variants in the dummy OneK1K dataset (`cellink.resources.get_dummy_onek1k`)
that the burden testing tutorial uses: VEP consequences in one file and CADD scores in another.

## VEP consequences

`variants_vep_annotated_reduced.txt.gz` holds the VEP 112 (GRCh38) annotations of these variants, all 190,765 rows,
reduced to the columns `#Uploaded_variation`, `Gene`, `Feature` and `Consequence`. The `##` header lines record the
VEP command; local paths are replaced by `[PATH]`.

## CADD scores

`CADD_GRCh38-v1.7_tutorial_variants.tsv.gz` holds the CADD v1.7 (GRCh38) scores of these variants, one row per
variant, in CADD's original file format: the copyright line and the column header `#Chrom Pos Ref Alt RawScore PHRED`,
then the rows as they appear in CADD's files. It is compressed with bgzip, like CADD's files.

- **Source:** the rows are copied unchanged from CADD v1.7's pre-scored GRCh38 files, `whole_genome_SNVs.tsv.gz` (SNVs)
  and `gnomad.genomes.r4.0.indel.tsv.gz` (indels), at
  <https://krishna.gs.washington.edu/download/CADD/v1.7/GRCh38/>. See <https://cadd.gs.washington.edu>.
- **Missing variants:** 143 indels of the dataset are not in CADD's pre-scored files, so they have no row and no score.
- **Copyright:** © University of Washington, Hudson-Alpha Institute for Biotechnology and Berlin Institute of Health at
  Charité - Universitätsmedizin Berlin 2013-2023. All rights reserved. The CADD team allowed cellink to include these
  scores.
- **License:** the scores are **not covered by the cellink license** (Apache-2.0). CADD scores are free for
  non-commercial use only. Commercial use needs a license from the University of Washington, see
  <https://cadd.gs.washington.edu>.
- **Citation:** if you use them, cite Schubach M, Maass T, Nazaretyan L, Röner S, Kircher M. CADD v1.7: using protein
  language models, regulatory CNNs and other nucleotide-level scores to improve genome-wide variant predictions.
  Nucleic Acids Res. 2024. doi:10.1093/nar/gkad989
