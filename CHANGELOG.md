# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog][],
and this project adheres to [Semantic Versioning][].

[keep a changelog]: https://keepachangelog.com/en/1.0.0/
[semantic versioning]: https://semver.org/spec/v2.0.0.html

## [Unreleased]

### Added

- `Skat.run_test` takes covariates `F`, resolved against `data` like `Y`.
- `target_level="subgroup"` in `at.get_model_matrix`, `at.GWAS`, `at.Skat.run_test` and `at.StructLMM` for a
  `HiData` with a subgroup level (`hd.S`): a formula reads the subgroup table, and `crepeat(x)` gives every subgroup
  the value of its group. `StructLMM` copies each donor's genotypes to that donor's subgroups. `GWAS` and `Skat`
  need at most one subgroup per donor.
- `missing="drop"` in `at.GWAS`, `at.Skat.run_test` and `at.StructLMM` leaves out rows with a missing value in the
  phenotype, covariates or environments. The default, `missing="raise"`, raises an error that says how many rows of
  each input are missing.
- `block_size` in `at.GWAS` (default 10,000): `test_association` reads and tests the variants in blocks of this size.
- Formulas in `at.get_model_matrix` (and so `GWAS`, `Skat`, `StructLMM`) accept a whole `obsm` table such as `gPCs`,
  which becomes one term per column, and variables inside stateful transforms such as `scale(age)` or
  `bs(age, df=3)`, which formulaic doesn't list as required. A name that isn't found gets a hint: use backticks for
  names such as `HLA-A`, `group_mean(x)` for a cell-level variable at the group level, `crepeat(x)` for a group-level
  variable at the cell or subgroup level.

### Changed

- `at.GWAS`, `at.Skat` and `at.StructLMM` take only a `HiData` or an `AnnData` (`data=`); phenotype, covariates and
  environments are formula strings resolved against it, and the variants are `data.G.X` (`HiData`) or `data.X`
  (`AnnData`). Arrays are no longer accepted.
- At each `target_level` of a `HiData`, `at.get_model_matrix` reads plain variables from the table of that level
  (`hd.G`, `hd.C` or `hd.S`) and the variables inside `group_mean(...)` or `crepeat(...)` from the other table. A
  column in both `hd.G.obs` and `hd.C.obs`, as `hd.aggregate(..., add_to_obs=True)` creates, no longer raises an
  error.
- `Skat.run_test` returns the p-value as a `float`, as its signature says; it returned a `(1, 1)` array.
- Variants are matched to the fitted rows by name, so the object passed to `test_association` or
  `interaction_test` may hold more rows than the model was fitted on.
- `Skat` and `StructLMM` p-values no longer need `chiscore` (conda only): they come from Imhof's integral, compiled
  with numba, and below 1e-8 from a saddlepoint approximation scaled to meet Imhof's value at 1e-8. Davies' method in `chiscore` returned p-values more
  than 1e10 times too small below 1e-8, and up to 0.12 off above 0.5. `numba` is now a declared dependency.
- `Skat` and `StructLMM` fit their null model with cellink's own REML code, derived from `limix-core` 1.0.2
  (Apache License 2.0; Lippert, Horta, Stegle, Casale), instead of `limix-core`. It fits one trait, profiles the
  noise variance and searches the variance ratio on a grid before refining, so it does not stop early or in the
  worse of two REML minima, as `limix-core`'s optimizer sometimes did. A StructLMM variant takes 1.3 / 2.1 / 5.8 ms
  instead of 8.3 / 8.9 / 14.5 ms at n = 1,000 / 5,000 / 20,000.
- `_skat_test(..., return_info=True)` and `StructLMM.info_opt` give a dict with the variances `s2r` and `s2n` and
  the REML value `LML`, instead of `limix-core`'s `(converged, optimizer info)` tuple.
- In `StructLMM.interaction_test`, a variant that is constant or collinear with the covariates gets p = NaN with a
  warning; before, `limix-core` raised a `LinAlgError` and stopped the scan. Linearly dependent covariates raise
  `CollinearCovariatesError` (a `ValueError`) when the `StructLMM` is created. A phenotype that is constant or fully
  explained by the covariates still gives p = 1, now with a warning, in `StructLMM` and `Skat`.

### Fixed

- A categorical variable inside `crepeat(...)` or `group_mean(...)` (and `group_max`, `group_median`, `group_first`)
  is coded as it would be next to an intercept, for example `crepeat(sex[T.male])`. Before, it got one column per
  level, which add up to the intercept, so the model matrix lost rank and `GWAS` returned wrong p-values with only an
  ill-conditioned matrix warning.

- cellink requires `formulaic>=1.2.2`, the first version that parses backtick-quoted names inside function calls.

- `Skat` counts the minor allele of each variant before applying the minor allele count threshold, the collapsed
  burden and the Beta(MAF; 1, 25) weights. Before, it used the frequency of the counted allele, so a variant whose
  counted allele was the common one got a weight near 0, and recoding a variant as `2 - x` changed the p-value.

### Removed

- The `at` extra. `formulaic`, the only package left in it, is now a core dependency, so `cellink.at` (`GWAS`,
  `StructLMM`, `Skat`) works after `pip install cellink-tools`.
- `limix-core` from the `at` and `rvat` extras, with `six` and `setuptools<82`, which it imported without declaring.
  It is now in the `test` extra, to compare cellink's null model against.
- The patch of `scipy.__getattr__` that `import cellink` applied for `limix-core`. It made `scipy.signal`, `scipy.io`
  and `scipy.datasets` raise `AttributeError` in every program that imported cellink.

- The `formula_resolver` tutorial, which used the array interface that this release removes.

- `exact` in `StructLMM.interaction_test`, with the approximate path that needed `limix-lmm`. Every variant gets
  the exact score test.

## [0.3.0]

Imputed dosages are kept, or called with a PLINK-style hard-call threshold. Records with several ALT alleles are split
into one biallelic record per ALT allele. The documentation page "Genotypes: hard calls, dosages and multi-allelic
variants" describes both.

### Added

- `io.stream_pgen_to_zarr(..., genotype_encoding="dosage")` stores the imputed ALT dosages of a PGEN as float32, with
  `nan` for missing calls, for association tests on dosages.
- `hard_call_threshold` in `io.stream_pgen_to_zarr`, `io.write_zarr_hd`, `io.from_sgkit_dataset`
  and `io.read_sgkit_zarr` calls genotypes from dosages as PLINK 2's `--hard-call-threshold` does: a
  dosage within the threshold of 0, 1 or 2 becomes that genotype, one further away a missing call. PLINK 2's default
  is 0.1; 0.5 calls every dosage.
- `io.from_sgkit_dataset(..., X_field="GP", hard_call=False)` (and `io.read_sgkit_zarr`) returns the expected ALT
  dosage from the genotype probabilities. Before, `hard_call` was ignored.
- `hard_call_threshold` in `io.to_plink` (default 0.1, PLINK 2's default) and in `io.to_pgen` with `dosages=False`.
- `pp.multiallelic_sites` marks variants at multi-allelic sites split into biallelic records (several records at
  one position).
- `multiallelic` in `io.from_sgkit_dataset`, `io.read_sgkit_zarr` and `io.stream_pgen_to_zarr`, and `--multiallelic`
  in `cellink-pgen`: records with several ALT alleles are split into one biallelic record per ALT allele
  (`"split"`, the default), dropped with a warning (`"drop"`) or rejected (`"error"`).
- `docs/tutorials/data/variant_annotation/`: annotation files for the burden testing tutorial's variants, so the
  tutorial runs without the full annotation file. `variants_vep_annotated_reduced.txt.gz` holds the VEP 112
  annotations reduced to the columns the tutorial uses. `CADD_GRCh38-v1.7_tutorial_variants.tsv.gz` holds the CADD
  v1.7 scores of the same variants in CADD's original file format and copyright header, shipped with the CADD team's
  permission. The CADD scores are not covered by the cellink license: they are free for non-commercial use only (see
  the `README.md` next to the files).

### Changed

- The 2-bit and int8 stores of `io.stream_pgen_to_zarr` keep PLINK's hard calls as written in the PGEN; calls without
  a hard call stay missing. Before, the 2-bit store filled them with the imputed dosage rounded to the nearest
  integer, without a threshold. `hard_call_threshold=0.5` calls every dosage as before.
- `io.write_zarr_hd` (and `io.write_hd`) writes a `G.X` that holds imputed dosages unencoded, keeping them, with a
  warning, instead of rounding them into the 2-bit store. Pass `hard_call_threshold` to store genotypes called from
  them as 2-bit calls.
- `io.to_plink`, and `io.to_pgen` with `dosages=False`, call dosages with `hard_call_threshold` (default 0.1): a dosage
  further than 0.1 from 0, 1 and 2 is written as missing. Before, every dosage was rounded to the nearest genotype;
  `hard_call_threshold=0.5` does that. Tools that export genotypes this way (`tl.external.run_tensorqtl` without
  `use_python_api`, `run_jaxqtl`, `run_saigeqtl`, `calculate_ld`, `calculate_pcs` and the LDSC steps from HiData) take
  it through `plink_export_kwargs`.
- `io.from_sgkit_dataset` and `io.read_sgkit_zarr` split records with more than one ALT allele into one biallelic
  record per ALT allele, counting that allele from `GT`, its own `DS` value or `GP`. Before, `X` counted all their
  ALT alleles together.
- `io.stream_pgen_to_zarr` splits PGEN records with more than one ALT allele the same way, reading each ALT allele
  with pgenlib. Before, they were read without their allele counts, so `X` counted all their ALT alleles together.
- `validate` fails on variants with several ALT alleles in `a1` and warns about multi-allelic sites split into
  biallelic records.

### Fixed

- `io.read_sgkit_zarr` and `io.from_sgkit_dataset` read `X_field="GP"` from the VCF `GP` field as vcf2zarr writes it
  (`call_GP`), and `X_field="DS"` from the dosages of an sgkit BGEN dataset (`call_dosage`). Before, both failed.
- With `X_field="GP"`, a call without genotype probabilities is `nan`. Before, the most likely genotype made it 0.
- An `X_field` whose data the dataset does not hold raises a `ValueError` naming it. Before, a warning was followed
  by an unrelated AnnData error.
- `tl.add_vep_annos_to_gdata` converts numeric annotation columns such as `CADD_RAW` to float on pandas 3. pandas 3
  reads text columns as the `str` dtype instead of `object`, so they stayed text and `run_burden_test` failed with
  `TypeError: can't multiply sequence by non-int of type 'float'`.
- `tl.add_vep_annos_to_gdata` keeps the row and column order of the VEP file. Before, the order changed between
  Python processes.
- `tl.add_vep_annos_to_gdata` reads gzipped VEP files (`.gz`).
- The burden testing tutorial no longer adds random noise to the expression before `gaussianize`, so it gives the same
  results on every run. `gaussianize` gives tied values one shared value.

### Deprecated

- `keep_multiallelic` in `io.from_sgkit_dataset`, `io.read_sgkit_zarr` and `io.read_plink` has no effect, with a
  `FutureWarning`: split records hold their own ALT allele in `a1`.

### Removed

- `io.read_bgen` raises a `NotImplementedError` pointing to PLINK 2. It read BGEN files with sgkit, whose BGEN reader
  is released for zarr 2 only, so it failed with the zarr 3 that cellink needs. Convert BGEN files to PGEN with
  `plink2 --bgen file.bgen ref-first --sample file.sample --make-pgen` and read them with `io.stream_pgen_to_zarr`.

## [0.2.0]

cellink works on `HiData` from the [HiData](https://github.com/theislab/hidata) package, which continues DonorData
under a new name. Names and the file format change; every analysis gives the same results.

### Changed

- Requires hidata 0.1.0 or newer instead of donordata. `cellink.DonorData` and `cellink.DonorDataSchemaError` are
  `cellink.HiData` and `cellink.HiDataSchemaError`.
- The donor level `dd.D` is the group level `hd.G`, which holds the genotypes with one row per donor, and the other
  names change as listed in the [HiData changelog](https://hidata.readthedocs.io/en/latest/changelog.html), for
  example `sel(G_obs=..., G_var=...)`, `n_groups` and the level names `"group"`, `"subgroup"` and `"cell"`. Columns such
  as `donor_id` keep their names, so `HiData(G=..., C=..., group_id="donor_id")` builds what
  `DonorData(D=..., C=...)` built.
- The argument `dd` is `hd` in `validate`, `pl.expression_by_genotype`, `tl.external.run_tensorqtl`,
  `tl.external.run_dense_trans_scan`, `tl.external.run_jaxqtl`, `tl.external.run_saigeqtl`,
  `tl.external.make_group_file`, `tl.external.run_mixmil`, `tl.external.calculate_pcs`, `tl.external.calculate_ld`,
  `tl.external.estimate_ld_scores_from_hidata`, `tl.external.make_annot_from_hidata`,
  `tl.external.compute_ld_scores_with_annotations_from_hidata` and `tl.external.run_magma_pipeline`, and
  `ld_source="dd_genotypes"` of `tl.external.run_magma_pipeline` is `ld_source="hd_genotypes"`.
- `io.read_dd`, `io.read_h5_dd`, `io.read_zarr_dd`, `io.write_dd`, `io.write_h5_dd` and `io.write_zarr_dd` are
  `io.read_hd`, `io.read_h5_hd`, `io.read_zarr_hd`, `io.write_hd`, `io.write_h5_hd` and `io.write_zarr_hd`. They write
  the HiData format, with the genotypes of a 2-bit store in `G/X`; `x_chunks` takes the key `"G"` and `io.write_hd`
  appends `.hd.h5` or `.hd.zarr`.
- `tl.external.estimate_ld_scores_from_donor_data`, `tl.external.make_annot_from_donor_data` and
  `tl.external.compute_ld_scores_with_annotations_from_donor_data` are `tl.external.estimate_ld_scores_from_hidata`,
  `tl.external.make_annot_from_hidata` and `tl.external.compute_ld_scores_with_annotations_from_hidata`.
- `pp.donor_level_obs_filter` and `pp.donor_level_var_filter` are `pp.group_level_obs_filter` and
  `pp.group_level_var_filter`, with `group_level_key` and `group_level_values`.
- `cellink.ml` and the `ml` extra are removed. `MILDataset`, `mil_collate_fn`, `get_array` and `ml.DonorMILModel`, now
  `GroupMILModel`, are in `hidata.ml` (`pip install "hidata[ml]"`), see the
  [HiData tutorial](https://hidata.readthedocs.io/en/latest/tutorials/mil_model.html). `MILDataset` takes and yields
  `group_*` fields, for example `split_groups` and `group_labels_key`, and `GroupMILModel` takes `n_input_group`
  instead of `n_input_donor`. The tutorial on dataloaders is replaced by the HiData tutorial.
- `target_level="donor"` of `at.get_model_matrix`, `at.GWAS`, `at.StructLMM` and `at.Skat.run_test` is
  `target_level="group"`.
- The formula functions `dmean`, `dmax`, `dmedian` and `dfirst` of `at`, which aggregate cells per group, are
  `group_mean`, `group_max`, `group_median` and `group_first`.
- `n_donors` of `sim_adata`, `sim_gdata` and `sim_mudata` in `cellink._core.dummy_data` is `n_groups`.
- `resources.get_dummy_onek1k` downloads `dummy_onek1k_dataset.hd.h5`, the same data in the HiData format, whose
  `G.uns["dummy_onek1k"]` has `n_groups` and `max_cells_per_group`; `docs/tutorials/generate_dummy_onek1k.py` takes
  `--n_groups` and `--max_cells_per_group`.
- The VEP configs `vep`, `vep_offline` and `vep_offline_local` of `tl.run_vep` annotate GRCh38, the build of OneK1K
  and the dummy dataset, instead of GRCh37, and the offline configs use CADD v1.7 for GRCh38.
- `at.fetch_slot` searches the levels `("G", "C")` by default.
- `DAnn` in `cellink._core` holds cellink's donor columns (`donor_id`, `donor_family_id`, `donor_paternal_id`,
  `donor_maternal_id` and `sex`) and no longer the field names of `MILDataset`.
- The tutorial DonorData basics is HiData basics.

### Added

- `io.read_*_hd` read the files and stores written by donordata and by cellink 0.1.0, including 2-bit genotype stores,
  and the older cellink files with the donor level in `G`. Writing such an object again stores it in the HiData format.

## [0.1.0] - 2026-11-20

### Changed

- Requires anndata 0.13.1 or newer, as DonorData does.
- `DonorData` comes from the [DonorData](https://github.com/theislab/donordata) package. The donor level is `dd.D`
  instead of `dd.G`, and an optional sample level `S` is available.
- `io.read_*_dd` and `io.write_*_dd` use DonorData's reading and writing and keep 2-bit genotype stores.
- The DonorData filters in `pp` and `ml.MILDataset` come from DonorData.

### Removed

- cellink's own `DonorData` class, the DonorData format specification and the EHR tutorial.
- `donor_key` of `tl.external.run_mixmil`.

### Fixed

- `tl.external.run_mixmil` builds one bag per row of `dd.D`.
- `sim_mudata` works with mudata 0.4.

## [0.0.2] - 2026-11-15

### Changed

- `tl.external.run_tensorqtl` adds no intercept covariate, which removed the first donor from every
  test

### Fixed

- `resources.get_gwas_catalog_study_summary_stats` and the eQTL Catalogue loaders give every column
  one type; a chromosome column mixed integers and strings (#158)

## [0.0.1] - 2026-11-15

### Added

- Config arguments (`config_path`/`config_file`) accept the name of a config shipped with cellink,
  e.g. `tl.external.configure_ldsc_runner("ldsc_docker")`
- `resources.get_eqtl_catalog_credible_sets` and `resources.get_eqtl_catalog_lbf`, and `region=` on
  `resources.get_eqtl_catalog_dataset_associations`
- `resources.get_pgs_catalog_score_file` in the public API, with `genome_build`, `data_home` and
  `refresh`
- `data_home` on `tl.external.run_magma_pipeline` and `tl.external.prepare_magma_inputs`
- `tl.external.build_known_cis_eqtls_from_tensorqtl`
- `io.to_pgen`, which writes PLINK 2 files (`.pgen`, `.pvar`, `.psam`), with dosages for non-integer
  values
- `lazy=True` on `io.read_h5_dd` and `io.read_dd`: dense `X` and layers are read from the file when
  computed, as with `io.read_zarr_dd`
- `jaxqtl` extra
- `sclinker` extra
- `n_jobs` on `tl.external.run_magma_pipeline`, `tl.external.genescores_to_annotations` and
  `tl.external.run_sclinker_heritability`
- `data_home` and `refresh` on `resources.get_gwas_catalog_study_summary_stats`
- `tl.external` exports `download_magma_references`, `get_gene_annotation` and `run_scprs`
- Tutorials: DonorData basics, scEPS
- API reference pages for sc-linker, scPRS, gsMap, MAGMA and cell-level LDSC

### Changed

- Python >= 3.12 is required; tested on Python 3.12 to 3.14. New minimum versions, e.g. numpy 2.2,
  pandas 2.3, scipy 1.15, anndata 0.12.2 and zarr 3.1
- `io.to_plink` writes PLINK 1 files without pandas-plink; `io.to_plink` and `io.to_pgen` read
  negative values of an integer genotype matrix as missing calls, as in int8 stores read with
  `backend="zarr"`
- `io.read_plink` reads `.bim` and `.fam` files separated by any whitespace, strips a trailing
  `.bed` from `path` and keeps chromosome code 0 as `"0"`
- `io.to_plink` writes ALT to `.bim` column 5 and `io.read_plink` counts that allele;
  `count_a1=False` reads files with REF in column 5
- `tl.external.run_tensorqtl` writes the genotypes with `io.to_pgen` and does not need plink2
- `io.read_zarr_dd` and `io.read_pgen_zarr` return missing genotype calls as NaN
- `io.from_sgkit_dataset` stores per-call fields as layers (`GENOTYPE_0`, `GENOTYPE_1`, ...) instead
  of in `uns`
- Install messages name the PyPI distribution, e.g. `pip install 'cellink-tools[pgen]'`
- Directly used dependencies are declared (numpy, scipy, h5py, matplotlib, seaborn, pyyaml, tqdm);
  `pynndescent<0.7`; the `datasets` extra requires `bio2zarr>=0.2`
- The `ldsc` extra does not include gsMap, which needs its own environment; the `scdrs` extra does
  not pin numpy<2
- The `scooby` extra does not include scooby, which is not on PyPI; the scooby functions show the
  command that installs it from GitHub (Python 3.12 only). The `tensorqtl` extra installs tensorqtl
  1.0.10, the version cellink's tensorQTL command line is written for, and only on Python < 3.14
- `DonorData` keeps the order of cells within each donor
- `tl.external.run_jaxqtl` runs the jaxqtl 0.3 subcommands `cis`, `nominal` and `trans`, with one
  parameter per jaxqtl option and `compute-pcs` for expression PCs (`expression_pcs`);
  `tl.external.read_jaxqtl_results` reads the result file of a scan
- `tl.external.run_jaxqtl` fits its count models to summed counts with a log library-size offset;
  `libsize_key` takes the library sizes from a per-cell total over all genes (e.g. `nCount_RNA`)
- `tl.external.compute_joint_nmf_programs` couples the gene loadings; sc-linker bedgraphs keep the
  largest score of overlapping intervals
- `tl.external.compute_nmf_programs` follows sc-linker (Jagadeesh et al. 2022): it factorizes the
  log-normalized expression in `adata.X` (not the `counts` layer) with scikit-learn's NMF and random
  initialization (torchnmf only with `device`), fits on the highly variable genes when they are
  annotated, correlates every expressed gene with the factors, collapses factors whose contributions
  correlate above 0.8 (`collapse_threshold`) and writes gene scores (`{prefix}_genescores.csv`)
- `tl.external.estimate_ld_scores_from_donor_data` uses a 1000 kb window
- `tl.coloc_susie` defaults to `p12=5e-6`
- `at.acat_test` ignores NaN p-values, rejects non-positive weights and rescales the weights to sum to 1
- `pp.variant_qc` applies `hwe_pval_threshold`
- sc-linker gene coordinates have one span per Ensembl gene
- `resources.get_onek1k` lifts positions to hg19 correctly and names genotype PCs `gPCs_1` to
  `gPCs_N`
- `resources.get_dummy_onek1k` loads a new tutorial dataset (300 donors, at most 420 cells per
  donor)
- External tool commands run without a shell; BioMart queries use HTTPS with retries; downloads are
  atomic; the `tensorqtl` extra installs rpy2

### Removed

- LIVI wrappers, extra, config and tutorial: LIVI's association testing imports pandas-plink, which
  requires numpy < 2. They are kept on the branch `feature/livi`
- `pandas-plink` and `bed-reader` from the core dependencies
- The `example.ipynb` placeholder notebook

### Fixed

- `tl.external.run_scdrs`, `run_seismic` and `run_seismic_torch` decide whether to normalize from
  the values of `X` and do not modify the input
- Default configs resolve inside the installed package; `LDSCRunner` and `SAIGEQTLRunner` raise for
  a missing config file
- eQTL Catalogue accessors use the current FTP/tabix distribution
- `SCLINKER_ENHANCER_LINKS_GENOME_BUILD` is GRCh37
- `DonorData.copy()` copies `G` and `C` only when they are views
- `io.read_zarr_dd` reads `X` and dense layers lazily; `DonorData.write_zarr_dd` chunks them
  (`x_chunks`)
- Headerless `.pvar` files; `io.from_sgkit_dataset` reads `chrom`, `a0` and `a1` as strings
- `pp.log_transform` and `pp.normalize` with `inplace=False` do not modify the input
- `Skat`, `StructLMM` and `at.utils.davies_pvalue` import their dependencies lazily
- `tl.external.__all__` lists only existing names
- `io.stream_pgen_to_zarr(return_adata=True)` returns the AnnData
- `tl.external.JointNMFWrapper` with current SciPy
- MAGMA's Entrez-to-Ensembl conversion uses the primary assembly and one Ensembl ID per gene; the
  MAGMA config ships with the package
- README and contributing links; `.gitignore` hid files under `tests/data/`
- `io.to_plink` wrote the maternal ID as paternal ID, truncated dosages and failed on missing sex
  values; it rounds dosages with a warning, raises for values outside [0, 2] and writes unknown sex
  as 0
- `io.to_plink` writes sex codes for "male"/"female" labels and 0/1 coding (`donor_sex_map`);
  negative codes, such as -1 from `io.read_plink`, are unknown
- `io.read_plink` keeps quantitative `.fam` phenotypes, which were read as missing (-1)
- `io.stream_pgen_to_zarr` keeps missing calls missing in int8 and sparse stores, indexes samples by
  IID and checks that all input files list the same samples
- `io.read_bgen` always raised; `io.from_sgkit_dataset(X_field="GP")` crashed; the sgkit readers'
  docs listed `X_field` values that raise
- NumPy 2, pandas 3, zarr 3, AnnData 0.13, SciPy 1.18, transformers 5 and rpy2 3.6: VCF Zarr
  alleles, `io.stream_pgen_to_zarr`, `DonorData.write_zarr_dd`, the tensorQTL wrappers,
  `tl.external.calculate_ld`, `calculate_pcs`, scooby model loading, `run_scdrs(group_analysis=...)`
  and the colocalization and gsMap tutorials
- `tl.external.run_jaxqtl` writes gene coordinates as integers, reads results from `out` and returns
  the output paths with `read_results=False`
- `resources.liftover_gwas_summary_stats` with float chromosome labels and NA positions
- Per-query caches of `get_gwas_catalog_studies`, `get_gwas_catalog_genes`, `get_pgs_catalog_scores`
  and `get_1000genomes_merge_alleles`
- `tl.external.run_tensorqtl`: `maf_threshold` in the Python API, `read_results=False`, early error
  without R or qvalue
- Covariates with missing values, including donor sex, raise in `run_tensorqtl`, `run_jaxqtl` and
  `run_saigeqtl`; `run_saigeqtl` restricts cis tests to the gene window
- Singularity runs set `--pwd /data`
- LDSC helpers accept `ld_wind_kb` or `ld_wind_snp` alone and pass `maf_min`
- MAGMA input preparation: p-value clipping, allele order, prefixes with dots
- `tl.external.load_gsmap_results` reads only the requested trait
- `tl.external.compute_nmf_programs` gave genes without counts the correlations of other genes
- `tl.coloc_abf` input checks and very strong signals; `tl.coloc_susie` with no credible sets
- Edge cases in `tl.build_pca_informed_prior`, `tl.subset_gene` and `tl.subset_genomic_region`
- `cellink.pp` filters with `inplace=True` filter the input
- `DonorData.sel` aligns boolean Series by label
- `ml.DonorMILModel` with `cell_mask` and multi-class targets
- `pl.expression_by_genotype`, `pl.manhattan`, `pl.qq` and `pl.enrichment_scatter`
- `validate` checks MuData genotypes
- Path arguments of the MAGMA, gsMap, sc-linker and S-LDSC helpers expand `~`
- An interrupted extraction of a 1000 Genomes archive is redone instead of being used as complete;
  data extracted by an earlier version is extracted once more
- sc-linker's `bedgraph_to_snp_annotation` without bedtools uses the same coordinates as bedtools
  and is vectorized
- Tutorials: colocalization, scdrs_seismic, clumping_pruning, pseudobulk_eqtl, the jaxqtl/tensorQTL
  and SAIGE-QTL eQTL tutorials, cell_level_ldsc_analysis (genome builds, LDSC-SEG control gene set),
  sclinker (RA GWAS, gene names, AllCoding control), magma_analysis_tutorial (MAGMA build for the
  operating system, also macOS) and run_dataloader; every tutorial runs in under an hour

### Known limitations

- Reading a sparse `X` or layer from a Zarr v3 store is slow (AnnData's sparse Zarr v3 reader)
