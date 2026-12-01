# Genotypes: hard calls, dosages and multi-allelic variants

`hd.G.X` holds one row per donor and one column per variant. Each value is the number of copies of the ALT
allele, `hd.G.var["a1"]`: a hard call (0, 1 or 2) or an imputed dosage between 0 and 2. Missing genotypes are
`NaN`.

cellink turns dosages into hard calls with a hard-call threshold, as PLINK 2 does. With 0.1, PLINK 2's default, a
dosage of 1.95 becomes 2 and 1.6 becomes missing. With 0.5, every dosage becomes its nearest genotype.

## Reading genotypes

We recommend PLINK 2 (PGEN) files. {func}`cellink.io.stream_pgen_to_zarr` streams them, at any size, into a
compact store that cellink reads quickly. Convert other formats with PLINK 2 first:

```bash
plink2 --vcf chr1.vcf.gz dosage=DS --make-pgen --out chr1  # dosage=DS keeps the dosages
plink2 --bgen chr1.bgen ref-first --sample chr1.sample --make-pgen --out chr1  # ref-last if ALT comes first
```

PLINK 2 cannot import dosages of multi-allelic records, so split those first with `bcftools norm -m-`.

```python
import cellink as cl

cl.io.stream_pgen_to_zarr("chr1", "chr1.zarr")  # hard calls
cl.io.stream_pgen_to_zarr("chr1", "chr1.zarr", genotype_encoding="dosage")  # dosages
cl.io.stream_pgen_to_zarr("chr1", "chr1.zarr", hard_call_threshold=0.1)  # hard calls from the dosages
gdata = cl.io.read_pgen_zarr("chr1.zarr")
```

cellink also reads VCF and PLINK 1 files directly:

```python
gdata = cl.io.read_sgkit_zarr("chr1.vcz")  # VCF converted with vcf2zarr; X_field="DS" for dosages
gdata = cl.io.read_plink("chr1")  # hard calls only
```

## Saving, testing and exporting

- {func}`cellink.io.write_zarr_hd` stores hard calls compactly and dosages unchanged. Pass
  `hard_call_threshold` to store hard calls instead.
- {func}`cellink.tl.external.run_tensorqtl` tests dosages with `dosages=True`, otherwise hard calls made with
  a threshold of 0.1. With `use_python_api=True` it tests `G.X` as it is.
- {func}`cellink.io.to_pgen` keeps dosages. {func}`cellink.io.to_plink` writes hard calls (threshold 0.1), so
  tools that read PLINK 1 files, such as jaxQTL, SAIGE-QTL, LDSC and MAGMA, get hard calls.

## Multi-allelic variants

A site with several ALT alleles, such as `C>T,G`, is split into one variant per ALT allele (`C>T` and `C>G`),
as `bcftools norm -m-` does. Each counts copies of its own ALT allele, so a donor with `T/G` has 1 in both.
This is the default for VCF and PGEN files. Pass `multiallelic="drop"` to remove such sites, or
`multiallelic="error"` to stop with an error.

PLINK 2 stores only hard calls for these sites. To keep only sites with one ALT allele:

```python
gdata = gdata[:, ~cl.pp.multiallelic_sites(gdata)]
```
