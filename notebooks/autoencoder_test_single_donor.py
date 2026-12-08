import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Autoencoder: Test a Single Donor

    How does a single-cell autoencoder represent the interferon response?
    """)


@app.cell
def _():
    import marimo as mo

    import itertools
    from typing import Literal

    import gseapy
    import pertpy.data
    import scanpy as sc
    from anndata.acc import A

    import numpy as np
    import sklearn as sk
    import scipy as sp
    import polars as pl

    import matplotlib.pyplot as plt
    import seaborn as sns

    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader
    from ignite.utils import manual_seed
    from ignite.metrics import Accuracy, Loss
    from ignite.handlers import EarlyStopping
    from ignite.engine import (
        Engine,
        Events,
        create_supervised_trainer,
        create_supervised_evaluator,
    )

    import single_cell_interp as sci

    sns.set_style("darkgrid")

    SEED = 99

    manual_seed(SEED)
    return gseapy, mo, nn, sci, torch


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Load Data
    """)


@app.cell
def _(gseapy, sci):
    adata = sci.data.load_data("kang2018")
    pathways_hallmark = gseapy.get_library(
        "MSigDB_Hallmark_2020", organism="Human"
    )
    return adata, pathways_hallmark


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Preprocess Data
    """)


@app.cell
def _(adata, pathways_hallmark, sci):
    ad, x_arr, gene_names, cell_types, donors, conditions = (
        sci.process.preprocess(
            adata=adata,
            min_cells=10,
            target_sum=1e4,
            n_top_genes=5_000,
            batch_key="replicate",
            extra_genes=pathways_hallmark["Interferon Alpha Response"],
        )
    )
    print(f"(cells, genes) = {x_arr.shape}")
    print(
        gene_names.shape,
        cell_types.shape,
        donors.shape,
        conditions.shape,
    )
    return cell_types, conditions, donors, gene_names, x_arr


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Train Model
    """)


@app.cell
def _(donors, sci):
    folds = sci.process.traintest_split_leaveonedonorout(
        donors=donors, n_test=1
    )

    fold_id = 0
    train_donors = folds[fold_id]["train"]
    test_donors = folds[fold_id]["test"]

    print(f"Number of folds = {len(folds)}")
    print(f"\nFold {fold_id} has the following.")
    print(f"train: {train_donors}")
    print(f"test: {test_donors}")
    return test_donors, train_donors


@app.cell
def _(conditions, donors, sci, test_donors, train_donors, x_arr):
    (
        train_loader,
        val_loader,
        test_loader,
        trainval_idx,
        train_idx,
        val_idx,
        test_idx,
    ) = sci.process.create_autonencoder_dataloader(
        x_arr=x_arr,
        donors=donors,
        train_donors=train_donors,
        test_donors=test_donors,
        conditions=conditions,
        val_size=0.1,
        batch_size=1024,
        seed=99,
    )
    return (
        test_idx,
        test_loader,
        train_idx,
        train_loader,
        trainval_idx,
        val_idx,
        val_loader,
    )


@app.cell
def _(test_idx, train_idx, val_idx):
    print(
        f"train: {len(train_idx)} cells | val: {len(val_idx)} cells | test: {len(test_idx)} cells"
    )


@app.cell
def _(gene_names, nn, sci, test_loader, torch, train_loader, val_loader):
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    model = sci.ml.AutoEncoder(
        n_genes=len(gene_names),
        n_hidden_1=256,
        n_hidden_2=100,
        n_latent=32,
    ).to(device)

    model, history = sci.ml.run_training(
        model=model,
        optimiser=torch.optim.Adam(model.parameters(), lr=1e-3),
        criterion=nn.MSELoss(),
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=device,
        epochs=100,
    )
    return device, history, model


@app.cell
def _(history, sci):
    sci.viz.plot_training_curves(history)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Analysis
    """)


@app.cell
def _(conditions, device, model, sci, test_idx, trainval_idx, x_arr):
    # run inference on all data at once
    h_arr, xhat_arr = sci.ml.run_inference(
        model=model, x_arr=x_arr, device=device
    )

    # create idx to subset arrays
    idx_trainval_ctrl, idx_trainval_stim = sci.analysis.split_idx_by_condition(
        trainval_idx,
        conditions,
    )

    idx_test_ctrl, idx_test_stim = sci.analysis.split_idx_by_condition(
        test_idx,
        conditions,
    )

    # subset the latent embedding
    h_trainval_ctrl, h_trainval_stim = (
        h_arr[idx_trainval_ctrl],
        h_arr[idx_trainval_stim],
    )

    h_test_ctrl, h_test_stim = (
        h_arr[idx_test_ctrl],
        h_arr[idx_test_stim],
    )

    # subset the reconstructions
    xhat_trainval_ctrl, xhat_trainval_stim = (
        xhat_arr[idx_trainval_ctrl],
        xhat_arr[idx_trainval_stim],
    )

    xhat_test_ctrl, xhat_test_stim = (
        xhat_arr[idx_test_ctrl],
        xhat_arr[idx_test_stim],
    )

    print(f"h_arr: {h_arr.shape}\nxhat_arr: {xhat_arr.shape}\n")

    print(
        "h (latent vectors encoded from cells)\n"
        f"train: {len(h_trainval_ctrl)} ctrl, {len(h_trainval_stim)} stim\n"
        f"test: {len(h_test_ctrl)} ctrl, {len(h_test_stim)} stim"
    )

    print(
        "\nxhat (cells reconstructed from latent vectors)\n"
        f"train: {len(xhat_trainval_ctrl)} ctrl, {len(xhat_trainval_stim)} stim \n"
        f"test:  {len(xhat_test_ctrl)} ctrl, {len(xhat_test_stim)} stim"
    )
    return (
        h_arr,
        h_test_ctrl,
        h_trainval_ctrl,
        h_trainval_stim,
        idx_test_ctrl,
        idx_test_stim,
        idx_trainval_ctrl,
        idx_trainval_stim,
        xhat_arr,
        xhat_test_ctrl,
    )


@app.cell
def _(device, h_test_ctrl, h_trainval_ctrl, h_trainval_stim, model, sci):
    ifn_direction = h_trainval_stim.mean(0) - h_trainval_ctrl.mean(0)

    h_trainval_ctrl_steered, xhat_trainval_ctrl_steered = (
        sci.analysis.steer_and_reconstruct(
            h_trainval_ctrl,
            ifn_direction,
            alpha=1.0,
            model=model,
            device=device,
        )
    )
    h_test_ctrl_steered, xhat_test_ctrl_steered = (
        sci.analysis.steer_and_reconstruct(
            h_test_ctrl,
            ifn_direction,
            alpha=1.0,
            model=model,
            device=device,
        )
    )

    print(
        "xhat (control cells reconstructed from steered latent vectors)\n"
        f"train: {len(xhat_trainval_ctrl_steered)} ctrl steered\n"
        f"test: {len(xhat_test_ctrl_steered)} ctrl steered"
    )
    return (
        h_test_ctrl_steered,
        h_trainval_ctrl_steered,
        xhat_test_ctrl_steered,
        xhat_trainval_ctrl_steered,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Control cells after steering with interferon

    PCA after steering and plot with various hues
    """)


@app.cell
def _(
    cell_types,
    donors,
    h_arr,
    h_test_ctrl_steered,
    h_trainval_ctrl_steered,
    idx_test_ctrl,
    idx_test_stim,
    idx_trainval_ctrl,
    idx_trainval_stim,
    sci,
):
    df_pca = sci.analysis.create_pca_df(
        h_arr=h_arr,
        h_steered={
            "train": h_trainval_ctrl_steered,
            "test": h_test_ctrl_steered,
        },
        split_idx={
            ("train", "ctrl"): idx_trainval_ctrl,
            ("train", "stim"): idx_trainval_stim,
            ("test", "ctrl"): idx_test_ctrl,
            ("test", "stim"): idx_test_stim,
        },
        cell_types=cell_types,
        donors=donors,
    )

    df_pca


@app.cell
def _(sci):
    def create_figure_steering_pca(
        h_arr, h_steered, split_idx, cell_types, donors
    ):
        df = sci.analysis.create_pca_df(
            h_arr, h_steered, split_idx, cell_types, donors
        )
        figs = {
            split: sci.viz.plot_steering_pca(df, split)
            for split in ("train", "test")
        }

        return figs

    return (create_figure_steering_pca,)


@app.cell
def _(
    cell_types,
    create_figure_steering_pca,
    donors,
    h_arr,
    h_test_ctrl_steered,
    h_trainval_ctrl_steered,
    idx_test_ctrl,
    idx_test_stim,
    idx_trainval_ctrl,
    idx_trainval_stim,
):
    figure_steering_pca = create_figure_steering_pca(
        h_arr=h_arr,
        h_steered={
            "train": h_trainval_ctrl_steered,
            "test": h_test_ctrl_steered,
        },
        split_idx={
            ("train", "ctrl"): idx_trainval_ctrl,
            ("train", "stim"): idx_trainval_stim,
            ("test", "ctrl"): idx_test_ctrl,
            ("test", "stim"): idx_test_stim,
        },
        cell_types=cell_types,
        donors=donors,
    )
    return (figure_steering_pca,)


@app.cell(expand_output=True)
def _(figure_steering_pca, mo):
    mo.vstack([figure_steering_pca["train"], figure_steering_pca["test"]])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Pathway score before and after steering
    """)


@app.cell
def _(sci):
    def pathway_score_figure(
        name,
        pathways,
        xhat_arr,
        xhat_steered,
        split_idx,
        gene_names,
        cell_types,
    ):
        """Look up the pathway by name, build the scores, and plot; the title always matches the data."""
        df, coverage = sci.analysis.create_pathway_score_df(
            xhat_arr,
            xhat_steered,
            split_idx,
            pathways[name],
            gene_names,
            cell_types,
        )
        return sci.viz.plot_pathway_score(df, name, coverage), df

    return (pathway_score_figure,)


@app.cell
def _(
    cell_types,
    gene_names,
    idx_test_ctrl,
    idx_test_stim,
    idx_trainval_ctrl,
    idx_trainval_stim,
    pathway_score_figure,
    pathways_hallmark,
    xhat_arr,
    xhat_test_ctrl_steered,
    xhat_trainval_ctrl_steered,
):
    _fig, _ = pathway_score_figure(
        name="Interferon Alpha Response",
        pathways=pathways_hallmark,
        xhat_arr=xhat_arr,
        xhat_steered={
            "train": xhat_trainval_ctrl_steered,
            "test": xhat_test_ctrl_steered,
        },
        split_idx={
            ("train", "ctrl"): idx_trainval_ctrl,
            ("train", "stim"): idx_trainval_stim,
            ("test", "ctrl"): idx_test_ctrl,
            ("test", "stim"): idx_test_stim,
        },
        gene_names=gene_names,
        cell_types=cell_types,
    )
    _fig


@app.cell
def _(
    cell_types,
    gene_names,
    idx_test_ctrl,
    idx_test_stim,
    idx_trainval_ctrl,
    idx_trainval_stim,
    pathway_score_figure,
    pathways_hallmark,
    xhat_arr,
    xhat_test_ctrl_steered,
    xhat_trainval_ctrl_steered,
):
    _fig, _ = pathway_score_figure(
        name="Interferon Gamma Response",
        pathways=pathways_hallmark,
        xhat_arr=xhat_arr,
        xhat_steered={
            "train": xhat_trainval_ctrl_steered,
            "test": xhat_test_ctrl_steered,
        },
        split_idx={
            ("train", "ctrl"): idx_trainval_ctrl,
            ("train", "stim"): idx_trainval_stim,
            ("test", "ctrl"): idx_test_ctrl,
            ("test", "stim"): idx_test_stim,
        },
        gene_names=gene_names,
        cell_types=cell_types,
    )
    _fig


@app.cell
def _(
    cell_types,
    gene_names,
    idx_test_ctrl,
    idx_test_stim,
    idx_trainval_ctrl,
    idx_trainval_stim,
    pathway_score_figure,
    pathways_hallmark,
    xhat_arr,
    xhat_test_ctrl_steered,
    xhat_trainval_ctrl_steered,
):
    _fig, _ = pathway_score_figure(
        name="Oxidative Phosphorylation",
        pathways=pathways_hallmark,
        xhat_arr=xhat_arr,
        xhat_steered={
            "train": xhat_trainval_ctrl_steered,
            "test": xhat_test_ctrl_steered,
        },
        split_idx={
            ("train", "ctrl"): idx_trainval_ctrl,
            ("train", "stim"): idx_trainval_stim,
            ("test", "ctrl"): idx_test_ctrl,
            ("test", "stim"): idx_test_stim,
        },
        gene_names=gene_names,
        cell_types=cell_types,
    )
    _fig


@app.cell
def _(
    gene_names,
    idx_test_ctrl,
    idx_test_stim,
    pathways_hallmark,
    sci,
    xhat_arr,
    xhat_test_ctrl_steered,
):
    _df = sci.analysis.create_pathway_delta_df(
        xhat_ctrl=xhat_arr[idx_test_ctrl],
        xhat_ctrl_steered=xhat_test_ctrl_steered,
        xhat_stim=xhat_arr[idx_test_stim],
        pathways=pathways_hallmark,
        gene_names=gene_names,
        min_genes=25,
    )

    sci.viz.plot_pathway_delta(
        _df,
        "Held-Out Donor: Hallmark Pathways (Steered vs Real)",
        label_top_n=8,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Which Genes Change the Most

    A heatmap of `cell x gene`.
    """)


@app.cell
def _(
    cell_types,
    gene_names,
    idx_test_ctrl,
    pathways_hallmark,
    sci,
    xhat_arr,
    xhat_test_ctrl_steered,
):
    sci.viz.plot_steering_delta_heatmap(
        xhat_ctrl=xhat_arr[idx_test_ctrl],
        xhat_ctrl_steered=xhat_test_ctrl_steered,
        cell_types=cell_types[idx_test_ctrl],
        gene_names=gene_names,
        genes_pathway=pathways_hallmark["Interferon Alpha Response"],
        title="Test Set: Change per Cell and Gene After Interferon Steering",
    )


@app.cell
def _(
    gene_names,
    pathways_hallmark,
    sci,
    xhat_test_ctrl,
    xhat_test_ctrl_steered,
):
    sci.analysis.find_most_steered_genes(
        xhat_ctrl_steered=xhat_test_ctrl_steered,
        xhat_ctrl=xhat_test_ctrl,
        gene_names=gene_names,
        gene_pathway=pathways_hallmark["Interferon Alpha Response"],
        top_n=10,
    )


if __name__ == "__main__":
    app.run()
