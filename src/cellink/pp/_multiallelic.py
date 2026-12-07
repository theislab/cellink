import anndata
import numpy as np
import pandas as pd

from cellink._core.data_fields import VAnn


def multiallelic_sites(adata: anndata.AnnData, chrom: str = VAnn.chrom, pos: str = VAnn.pos) -> np.ndarray:
    """Mark variants at multi-allelic sites, where several biallelic records share one position.

    Multi-allelic sites split into biallelic records (e.g. by ``bcftools norm -m-`` or an
    imputation server) appear as one record per ALT allele, each coding its ALT allele against
    all other alleles. Association tests treat every such record as a separate biallelic
    variant; drop them with ``adata[:, ~multiallelic_sites(adata)]`` to test biallelic sites only.

    Parameters
    ----------
    adata
        Genotype AnnData with variants in `var`.
    chrom, pos
        Columns of `adata.var` with the chromosome and position.

    Returns
    -------
    np.ndarray
        Boolean array over variants, True for every record that shares its chromosome and
        position with another record.
    """
    key = pd.MultiIndex.from_arrays([adata.var[chrom].astype(str).to_numpy(), adata.var[pos].to_numpy()])
    return np.asarray(key.duplicated(keep=False))
