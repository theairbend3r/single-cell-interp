import itertools

import numpy as np
import sklearn as sk

import scanpy as sc
from anndata.acc import A

import torch
from torch.utils.data import TensorDataset, DataLoader


def preprocess(
    adata: sc.AnnData,
    min_cells: int,
    target_sum: float,
    n_top_genes: int,
    batch_key: str,
    extra_genes: list[str] | None,
) -> tuple[sc.AnnData, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:

    ad = adata.copy()
    sc.pp.filter_genes(ad, min_cells=min_cells)
    sc.pp.normalize_total(ad, target_sum=target_sum)
    sc.pp.log1p(ad)
    sc.pp.highly_variable_genes(ad, n_top_genes=n_top_genes, batch=A.obs[batch_key])

    gene_mask = ad.var["highly_variable"]
    if extra_genes is not None:
        gene_mask = gene_mask | ad.var_names.isin(extra_genes)

    ad = ad[:, gene_mask].copy()

    x_arr = ad.X.toarray()
    gene_names = ad.var_names.to_numpy()
    cell_types = ad.obs["cell_type"].astype(str).to_numpy()
    donors = ad.obs[batch_key].astype(str).to_numpy()
    conditions = ad.obs["label"].astype(str).to_numpy()

    return ad, x_arr, gene_names, cell_types, donors, conditions


def traintest_split_leaveonedonorout(donors, n_test):
    donors_unique = sorted(np.unique(donors).tolist())
    folds = [
        {
            "test": list(test),
            "train": [r for r in donors_unique if r not in test],
        }
        for test in itertools.combinations(donors_unique, n_test)
    ]

    return folds

