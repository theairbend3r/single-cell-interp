import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", auto_download=["ipynb"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Analysis: Single Test Donor

    How does an autoencoder represent the interferon response in single-cell RNA-seq of PBMCs? The model is trained on 7 donors 1 donor held out as the test set.
    """)


@app.cell
def _():
    import marimo as mo

    from dataclasses import dataclass, asdict

    import gseapy
    import torch

    import single_cell_interp as sci

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"Using device = {device}.")
    return asdict, dataclass, device, gseapy, mo, sci, torch


@app.cell
def _(asdict, dataclass, mo):
    @dataclass(frozen=True)
    class Config:
        # data
        dataset: str = "kang2018"
        seed: int = 99

        # preprocess
        min_cells: int = 10
        target_sum: float = 1e4
        n_top_genes: int = 5_000
        batch_key: str = "replicate"
        extra_genes: list[str] | None = (
            None  # pathways_hallmark["Interferon Alpha Response"]
        )

        # train-test split
        val_size: float = 0.1

        # ml
        batch_size: int = 1024
        lr: float = 1e-3
        n_hidden: tuple[int, ...] = (512, 256, 128, 64)
        n_latent: int = 64
        epochs: int = 300

        # steer
        steer_alpha: float = 1.0

    cfg = Config()

    mo.md(
        "## Config\n\n" + "\n".join(f"- **{k}**: `{v}`" for k, v in asdict(cfg).items())
    )
    return (cfg,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Load Data
    """)


@app.cell
def _(cfg, gseapy, sci):
    adata = sci.data.load_data(cfg.dataset)
    pathways_hallmark = gseapy.get_library("MSigDB_Hallmark_2020", organism="Human")

    print("Before pre-processing\n")
    print(f"(cells, genes) = {adata.shape}")
    return adata, pathways_hallmark


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Preprocess Data
    """)


@app.cell
def _(adata, cfg, sci):
    ad, x_arr, gene_names, cell_types, donors, conditions = sci.process.preprocess(
        adata=adata,
        min_cells=cfg.min_cells,
        target_sum=cfg.target_sum,
        n_top_genes=cfg.n_top_genes,
        batch_key=cfg.batch_key,
        extra_genes=cfg.extra_genes,
    )
    print("After pre-procesing\n")
    print(f"x_arr (cells, genes) = {x_arr.shape}")
    print(
        f"gene_names: {gene_names.shape} (one name per gene, i.e. per column of x_arr)"
    )
    print(
        f"cell_types: {cell_types.shape} (one cell type per cell, i.e. per row of x_arr)"
    )
    print(f"donors: {donors.shape} (one donor per cell)")
    print(f"conditions: {conditions.shape} (one condition, ctrl/stim, per cell)")
    return cell_types, conditions, donors, gene_names, x_arr


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Train Model
    """)


@app.cell
def _(donors, sci):
    folds = sci.process.traintest_split_leaveonedonorout(donors=donors, n_test=1)

    fold_id = 0
    train_donors = folds[fold_id]["train"]
    test_donors = folds[fold_id]["test"]

    print(f"Number of folds = {len(folds)}")
    print(f"\nFold {fold_id} has the following.")
    print(f"train: {train_donors}")
    print(f"test: {test_donors}")
    return test_donors, train_donors


@app.cell
def _(cfg, conditions, donors, sci, test_donors, train_donors, x_arr):
    (
        train_loader,
        val_loader,
        test_loader,
        trainval_idx,
        train_idx,
        val_idx,
        test_idx,
    ) = sci.ml.create_autonencoder_dataloader(
        x_arr=x_arr,
        donors=donors,
        train_donors=train_donors,
        test_donors=test_donors,
        conditions=conditions,
        val_size=cfg.val_size,
        batch_size=cfg.batch_size,
        seed=cfg.seed,
    )

    print(
        f"train: {len(train_idx)} cells | val: {len(val_idx)} cells | test: {len(test_idx)} cells"
    )
    return test_idx, test_loader, train_loader, trainval_idx, val_loader


@app.cell
def _(
    cfg,
    device,
    gene_names,
    sci,
    test_loader,
    torch,
    train_loader,
    val_loader,
):
    sci.ml.seed_everything(cfg.seed)

    model = sci.ml.AutoEncoder(
        n_genes=len(gene_names),
        n_hidden=cfg.n_hidden,
        n_latent=cfg.n_latent,
    ).to(device)

    print(model)

    model, history = sci.ml.run_training(
        model=model,
        optimiser=torch.optim.Adam(model.parameters(), lr=cfg.lr),
        criterion=torch.nn.MSELoss(),
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=device,
        epochs=cfg.epochs,
    )
    return history, model


@app.cell
def _(history, sci):
    sci.viz.plot_training_curves(history)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Run Inference.
    """)


@app.cell
def _(conditions, device, model, sci, test_idx, trainval_idx, x_arr):
    # run inference on all data at once
    h_arr, xhat_arr = sci.ml.run_inference(model=model, x_arr=x_arr, device=device)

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
def _(cfg, test_idx, trainval_idx, x_arr, xhat_arr):
    import numpy as np
    import sklearn as sk

    def mse(a, b):
        return float(((a - b) ** 2).mean())

    def compare_nn_to_pca(x_train, x_test, xhat_test_nn, n_latent, seed):
        pca = sk.decomposition.PCA(n_components=n_latent, random_state=seed).fit(
            x_train
        )
        xhat_test_pca = pca.inverse_transform(pca.transform(x_test))
        xhat_test_mean = np.broadcast_to(x_train.mean(0), x_test.shape)

        return {
            "AE": mse(xhat_test_nn, x_test),
            "PCA": mse(xhat_test_pca, x_test),
            "mean cell": mse(xhat_test_mean, x_test),
        }

    compare_nn_to_pca(
        x_train=x_arr[trainval_idx],
        x_test=x_arr[test_idx],
        xhat_test_nn=xhat_arr[test_idx],
        n_latent=cfg.n_latent,
        seed=cfg.seed,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Analysis
    """)


@app.cell
def _(cfg, device, h_test_ctrl, h_trainval_ctrl, h_trainval_stim, model, sci):
    ifn_direction = h_trainval_stim.mean(0) - h_trainval_ctrl.mean(0)

    h_trainval_ctrl_steered, xhat_trainval_ctrl_steered = (
        sci.analysis.steer_and_reconstruct(
            h_trainval_ctrl,
            ifn_direction,
            alpha=cfg.steer_alpha,
            model=model,
            device=device,
        )
    )
    h_test_ctrl_steered, xhat_test_ctrl_steered = sci.analysis.steer_and_reconstruct(
        h_test_ctrl,
        ifn_direction,
        alpha=cfg.steer_alpha,
        model=model,
        device=device,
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
def _(cfg, sci):
    def create_figure_steering_pca(h_arr, h_steered, split_idx, cell_types, donors):
        df = sci.analysis.create_pca_df(
            h_arr, h_steered, split_idx, cell_types, donors, seed=cfg.seed
        )
        figs = {
            split: sci.viz.plot_steering_pca(df, split) for split in ("train", "test")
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
        min_genes=20,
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


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
