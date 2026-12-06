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

    sns.set_style("darkgrid")

    SEED = 99

    manual_seed(SEED)
    return (
        A,
        DataLoader,
        EarlyStopping,
        Engine,
        Events,
        Loss,
        TensorDataset,
        gseapy,
        itertools,
        mo,
        nn,
        np,
        pertpy,
        pl,
        plt,
        sc,
        sk,
        sns,
        torch,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Load Data
    """)


@app.cell
def _(pertpy, sc):
    def load_data(name: str) -> sc.AnnData:
        match name:
            case "kang2018":
                adata = pertpy.data.kang_2018()
                adata.var_names_make_unique()

                return adata
            case _:
                raise ValueError("Dataset not supported.")

    return (load_data,)


@app.cell
def _(gseapy, load_data):
    adata = load_data("kang2018")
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
def _(A, np, sc):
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

    return (preprocess,)


@app.cell
def _(adata, pathways_hallmark, preprocess):
    ad, x_arr, gene_names, cell_types, donors, conditions = preprocess(
        adata=adata,
        min_cells=10,
        target_sum=1e4,
        n_top_genes=5_000,
        batch_key="replicate",
        extra_genes=pathways_hallmark["Interferon Alpha Response"],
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
def _(donors, itertools, np):
    def traintest_split_leaveonedonorout(donors, n_test=1):
        donors_unique = sorted(np.unique(donors).tolist())
        folds = [
            {
                "test": list(test),
                "train": [r for r in donors_unique if r not in test],
            }
            for test in itertools.combinations(donors_unique, n_test)
        ]

        return folds

    folds = traintest_split_leaveonedonorout(donors=donors, n_test=1)

    fold_id = 0
    train_donors = folds[fold_id]["train"]
    test_donors = folds[fold_id]["test"]

    print(f"Number of folds = {len(folds)}")
    print(f"\nFold {fold_id} has the following.")
    print(f"train: {train_donors}")
    print(f"test: {test_donors}")
    return test_donors, train_donors


@app.cell
def _(DataLoader, TensorDataset, np, sk, torch):
    def create_autonencoder_dataloader(
        x_arr,
        donors,
        train_donors,
        test_donors,
        conditions,
        val_size,
        batch_size,
        seed,
    ):
        trainval_idx = np.where(np.isin(donors, train_donors))[0]
        test_idx = np.where(np.isin(donors, test_donors))[0]

        strata = np.char.add(
            np.char.add(donors.astype(str), "_"), conditions.astype(str)
        )

        train_idx, val_idx = sk.model_selection.train_test_split(
            trainval_idx,
            test_size=val_size,
            random_state=seed,
            stratify=strata[trainval_idx],
        )

        x_all = torch.tensor(x_arr, dtype=torch.float32)
        x_train = x_all[train_idx]
        x_val = x_all[val_idx]
        x_test = x_all[test_idx]

        train_loader = DataLoader(
            TensorDataset(x_train), batch_size=batch_size, shuffle=True
        )
        val_loader = DataLoader(
            TensorDataset(x_val), batch_size=batch_size, shuffle=False
        )
        test_loader = DataLoader(
            TensorDataset(x_test), batch_size=batch_size, shuffle=False
        )

        return (
            train_loader,
            val_loader,
            test_loader,
            trainval_idx,
            train_idx,
            val_idx,
            test_idx,
        )

    return (create_autonencoder_dataloader,)


@app.cell
def _(
    conditions,
    create_autonencoder_dataloader,
    donors,
    test_donors,
    train_donors,
    x_arr,
):
    (
        train_loader,
        val_loader,
        test_loader,
        trainval_idx,
        train_idx,
        val_idx,
        test_idx,
    ) = create_autonencoder_dataloader(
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
def _(nn):
    class AutoEncoder(nn.Module):
        def __init__(self, n_genes, n_hidden_1, n_hidden_2, n_latent):
            super().__init__()
            self.enc = nn.Sequential(
                nn.Linear(n_genes, n_hidden_1),
                nn.ReLU(),
                nn.Linear(n_hidden_1, n_hidden_2),
                nn.ReLU(),
                nn.Linear(n_hidden_2, n_latent),
            )
            self.dec = nn.Sequential(
                nn.Linear(n_latent, n_hidden_2),
                nn.ReLU(),
                nn.Linear(n_hidden_2, n_hidden_1),
                nn.ReLU(),
                nn.Linear(n_hidden_1, n_genes),
            )

        def forward(self, x):
            h = self.enc(x)
            xhat = self.dec(h)
            return h, xhat

    return (AutoEncoder,)


@app.cell
def _(EarlyStopping, Engine, Events, Loss, test_loader, torch):
    def run_training(
        model,
        optimiser,
        criterion,
        train_loader,
        val_loader,
        device,
        epochs,
    ):
        def train_step(engine, batch):
            model.train()
            x = batch[0].to(device)
            optimiser.zero_grad()
            _, x_hat = model(x)
            loss = criterion(x_hat, x)
            loss.backward()
            optimiser.step()
            return loss.item()

        def eval_step(engine, batch):
            model.eval()
            with torch.no_grad():
                x = batch[0].to(device)
                _, x_hat = model(x)
                return x_hat, x

        def score_function(engine):
            return -engine.state.metrics["loss"]

        trainer = Engine(train_step)
        train_evaluator = Engine(eval_step)
        val_evaluator = Engine(eval_step)

        Loss(criterion).attach(train_evaluator, "loss")
        Loss(criterion).attach(val_evaluator, "loss")

        history = []

        early_stop = EarlyStopping(
            patience=20, score_function=score_function, trainer=trainer
        )

        val_evaluator.add_event_handler(Events.COMPLETED, early_stop)

        @trainer.on(Events.EPOCH_COMPLETED)
        def log_results(engine):
            train_evaluator.run(train_loader)
            val_evaluator.run(val_loader)
            tr = train_evaluator.state.metrics["loss"]
            va = val_evaluator.state.metrics["loss"]
            history.append(
                {"epoch": engine.state.epoch, "train": tr, "val": va}
            )

            if engine.state.epoch % 10 == 0:
                print(
                    f"Epoch {engine.state.epoch:3d} | train MSE {tr:.4f} | val MSE {va:.4f}"
                )

        trainer.run(train_loader, max_epochs=epochs)

        val_evaluator.run(train_loader)
        print(f"\nTrain MSE: {val_evaluator.state.metrics['loss']:.4f}")

        val_evaluator.run(test_loader)
        print(f"Test MSE: {val_evaluator.state.metrics['loss']:.4f}")

        return model, history

    return (run_training,)


@app.cell
def _(
    AutoEncoder,
    gene_names,
    nn,
    run_training,
    torch,
    train_loader,
    val_loader,
):
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    model = AutoEncoder(
        n_genes=len(gene_names),
        n_hidden_1=256,
        n_hidden_2=100,
        n_latent=32,
    ).to(device)

    model, history = run_training(
        model=model,
        optimiser=torch.optim.Adam(model.parameters(), lr=1e-3),
        criterion=nn.MSELoss(),
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=100,
    )
    return device, history, model


@app.cell
def _(history, pl, plt):
    def plot_training_curves(history):
        df_hist = pl.DataFrame(history)

        fig, ax = plt.subplots(figsize=(15, 4))
        ax.plot(df_hist["epoch"], df_hist["train"], label="train")
        ax.plot(df_hist["epoch"], df_hist["val"], label="val")
        ax.set(xlabel="Epoch", ylabel="MSE", title="Model Training Curve")
        ax.legend()

        return fig

    plot_training_curves(history)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Analysis
    """)


@app.cell
def _(torch):
    def run_inference(model, x_arr, device):
        x_arr = torch.as_tensor(x_arr, dtype=torch.float32)

        model.eval()
        with torch.no_grad():
            h, xhat = model(x_arr.to(device))

        h = h.cpu().numpy()
        xhat = xhat.cpu().numpy()

        return h, xhat

    return (run_inference,)


@app.function
def split_idx_by_condition(idx, conditions):
    is_ctrl = conditions[idx] == "ctrl"
    is_stim = conditions[idx] == "stim"

    idx_ctrl = idx[is_ctrl]
    idx_stim = idx[is_stim]

    return (idx_ctrl, idx_stim)


@app.cell
def _(conditions, device, model, run_inference, test_idx, trainval_idx, x_arr):
    # run inference on all data at once
    h_arr, xhat_arr = run_inference(model=model, x_arr=x_arr, device=device)

    # create idx to subset arrays
    idx_trainval_ctrl, idx_trainval_stim = split_idx_by_condition(
        trainval_idx,
        conditions,
    )

    idx_test_ctrl, idx_test_stim = split_idx_by_condition(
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
def _(torch):
    def steer_and_reconstruct(h, direction, alpha, model, device):

        # steer latent emb
        h_steered = h + (alpha * direction)

        # reconstruct cells from steered latent emb
        with torch.no_grad():
            xhat_steered = (
                model.dec(torch.as_tensor(h_steered, device=device))
                .cpu()
                .numpy()
            )

        return h_steered, xhat_steered

    return (steer_and_reconstruct,)


@app.cell
def _(
    device,
    h_test_ctrl,
    h_trainval_ctrl,
    h_trainval_stim,
    model,
    steer_and_reconstruct,
):
    ifn_direction = h_trainval_stim.mean(0) - h_trainval_ctrl.mean(0)

    h_trainval_ctrl_steered, xhat_trainval_ctrl_steered = (
        steer_and_reconstruct(
            h_trainval_ctrl,
            ifn_direction,
            alpha=1.0,
            model=model,
            device=device,
        )
    )
    h_test_ctrl_steered, xhat_test_ctrl_steered = steer_and_reconstruct(
        h_test_ctrl,
        ifn_direction,
        alpha=1.0,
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
def _(pl, sk):
    def create_pca_df(h_arr, h_steered, split_idx, cell_types, donors):

        pca = sk.decomposition.PCA(n_components=2).fit(h_arr)

        frames = []
        for (split, condition), i in split_idx.items():
            groups = [(condition, h_arr[i])]

            if condition == "ctrl":
                groups.append(("ctrl_steered", h_steered[split]))

            for cond, h in groups:
                p = pca.transform(h)
                frames.append(
                    pl.DataFrame(
                        {
                            "pc1": p[:, 0],
                            "pc2": p[:, 1],
                            "condition": cond,
                            "split": split,
                            "cell_type": cell_types[i],
                            "donor": donors[i],
                        }
                    )
                )

        return pl.concat(frames)

    return (create_pca_df,)


@app.cell
def _(
    cell_types,
    create_pca_df,
    donors,
    h_arr,
    h_test_ctrl_steered,
    h_trainval_ctrl_steered,
    idx_test_ctrl,
    idx_test_stim,
    idx_trainval_ctrl,
    idx_trainval_stim,
):
    df_pca = create_pca_df(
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
def _(create_pca_df, np, pl, plt, sns):
    def plot_steering_pca(df, split):

        n_cols = 4

        df = df.filter(pl.col("split") == split)
        pdf = df.to_pandas()

        conditions_unique = ["ctrl", "ctrl_steered", "stim"]
        donors_unique = sorted(df["donor"].unique().to_list())
        cell_types_unique = sorted(df["cell_type"].unique().to_list())

        n_rows_celltypes = int(np.ceil(len(cell_types_unique) / n_cols))

        fig = plt.figure(
            figsize=(4 * n_cols, 3 * (n_rows_celltypes + 1.3)),
            constrained_layout=True,
        )

        subfigs = fig.subfigures(2, 1, height_ratios=[1.3, n_rows_celltypes], squeeze=False)
        top, bottom = subfigs[:, 0]

        # top: all cells by condition and by donor
        ax_top = top.subplots(1, 2, sharex=True, sharey=True, squeeze=False)[0]

        for ax, hue, order in [
            (ax_top[0], "condition", conditions_unique),
            (ax_top[1], "donor", donors_unique),
        ]:
            sns.scatterplot(
                pdf,
                x="pc1",
                y="pc2",
                hue=hue,
                hue_order=order,
                s=4,
                alpha=0.5,
                linewidth=0,
                ax=ax,
            )
            ax.set(title=f"By {hue}")
            ax.legend(markerscale=5)

        # bottom: one panel per cell type
        ax_ct = bottom.subplots(n_rows_celltypes, n_cols, sharex=True, sharey=True, squeeze=False)

        for ax, ct in zip(ax_ct.flat, cell_types_unique):
            ax.scatter(pdf["pc1"], pdf["pc2"], s=1, c="lightgrey")

            sns.scatterplot(
                df.filter(pl.col("cell_type") == ct).to_pandas(),
                x="pc1",
                y="pc2",
                hue="condition",
                hue_order=conditions_unique,
                s=5,
                alpha=0.7,
                linewidth=0,
                ax=ax,
                legend=False,
            )
            ax.set(title=ct)

        top.suptitle(f"All cells (donors: {', '.join(donors_unique)})", fontsize=14)

        # one shared legend for the bottom section
        handles, labels = ax_top[0].get_legend_handles_labels()
        bottom.legend(
            handles,
            labels,
            loc="outside upper center",
            ncol=len(labels),
            markerscale=5,
            frameon=False,
            title="By cell type (grey = all cells, colours = condition)",
            title_fontsize=14,
        )

        fig.suptitle(f"Latent Space Steering - {split.title()} Split", fontsize=16)

        return fig

    def create_figure_steering_pca(h_arr, h_steered, split_idx, cell_types, donors):
        df = create_pca_df(h_arr, h_steered, split_idx, cell_types, donors)
        figs = {split: plot_steering_pca(df, split) for split in ("train", "test")}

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
        h_steered={"train": h_trainval_ctrl_steered, "test": h_test_ctrl_steered},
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
def _(np, pl, plt, sns):
    def create_pathway_score_df(xhat_arr, xhat_steered, split_idx, pathway, gene_names, cell_types):
        idx_genes = np.where(np.isin(gene_names, pathway))[0]

        frames = []
        for (split, condition), i in split_idx.items():
            groups = [(condition, xhat_arr[i])]
            if condition == "ctrl":
                groups.append(("ctrl_steered", xhat_steered[split]))
            for cond, xhat in groups:
                frames.append(
                    pl.DataFrame(
                        {
                            "cell_type": cell_types[i],
                            "condition": cond,
                            "split": split,
                            "score": xhat[:, idx_genes].mean(axis=1),
                        }
                    )
                )

        coverage = {"n_in_model": len(idx_genes), "n_in_pathway": len(set(pathway))}
        return pl.concat(frames), coverage

    def plot_pathway_score(df, title, coverage, splits=("train", "test")):
        conditions_unique = ["ctrl", "ctrl_steered", "stim"]
        cell_types_unique = sorted(df["cell_type"].unique().to_list())

        fig, axes = plt.subplots(
            len(splits),
            1,
            figsize=(15, 3.5 * len(splits)),
            sharex=True,
            sharey=True,
            layout="constrained",
            squeeze=False,
        )
        for ax, split in zip(axes[:, 0], splits):
            sns.violinplot(
                df.filter(pl.col("split") == split).to_pandas(),
                x="cell_type",
                y="score",
                hue="condition",
                order=cell_types_unique,
                hue_order=conditions_unique,
                cut=0,
                inner="quartile",
                ax=ax,
            ).set(title=f"{split.title()} Split", ylabel="score", xlabel="")

        fig.suptitle(
            f"{title} ({coverage['n_in_model']}/{coverage['n_in_pathway']} genes in model)",
            fontsize=16,
        )
        return fig

    def pathway_score_figure(
        name, pathways, xhat_arr, xhat_steered, split_idx, gene_names, cell_types
    ):
        """Look up the pathway by name, build the scores, and plot; the title always matches the data."""
        df, coverage = create_pathway_score_df(
            xhat_arr, xhat_steered, split_idx, pathways[name], gene_names, cell_types
        )
        return plot_pathway_score(df, name, coverage), df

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
        xhat_steered={"train": xhat_trainval_ctrl_steered, "test": xhat_test_ctrl_steered},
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
        xhat_steered={"train": xhat_trainval_ctrl_steered, "test": xhat_test_ctrl_steered},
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
        xhat_steered={"train": xhat_trainval_ctrl_steered, "test": xhat_test_ctrl_steered},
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
def _(np, pl, plt):
    def create_pathway_delta_df(
        xhat_ctrl, xhat_ctrl_steered, xhat_stim, pathways, gene_names, min_genes=25
    ):
        rows = []

        for name, genes in pathways.items():
            idx_g = np.where(np.isin(gene_names, genes))[0]
            if len(idx_g) < min_genes:
                continue
            base = xhat_ctrl[:, idx_g].mean()
            rows.append(
                {
                    "pathway": name,
                    "n_in_model": len(idx_g),
                    "n_in_pathway": len(set(genes)),
                    "delta_steered": xhat_ctrl_steered[:, idx_g].mean() - base,
                    "delta_real": xhat_stim[:, idx_g].mean() - base,
                }
            )

        return pl.DataFrame(rows).sort("delta_real", descending=True)

    def plot_pathway_delta(df, title, label_top_n=7):
        fig, ax = plt.subplots(figsize=(15, 7), constrained_layout=True)
        ax.scatter(df["delta_real"], df["delta_steered"], s=df["n_in_model"], alpha=0.6)

        for r in df.head(label_top_n).iter_rows(named=True):
            ax.annotate(
                r["pathway"],
                (r["delta_real"], r["delta_steered"]),
                xytext=(6, 0),
                textcoords="offset points",
            )

        vals = df.select(["delta_real", "delta_steered"]).to_numpy()
        lim = [vals.min(), vals.max()]

        ax.plot(lim, lim, color="gray", ls="--")
        ax.set(xlabel="real change (stim − ctrl)", ylabel="steered change (steered − ctrl)")

        fig.suptitle(f"{title} (dot size = genes in model)", fontsize=16)

        return fig

    return create_pathway_delta_df, plot_pathway_delta


@app.cell
def _(
    create_pathway_delta_df,
    gene_names,
    idx_test_ctrl,
    idx_test_stim,
    pathways_hallmark,
    plot_pathway_delta,
    xhat_arr,
    xhat_test_ctrl_steered,
):
    _df = create_pathway_delta_df(
        xhat_ctrl=xhat_arr[idx_test_ctrl],
        xhat_ctrl_steered=xhat_test_ctrl_steered,
        xhat_stim=xhat_arr[idx_test_stim],
        pathways=pathways_hallmark,
        gene_names=gene_names,
        min_genes=25,
    )

    plot_pathway_delta(_df, "Held-Out Donor: Hallmark Pathways (Steered vs Real)", label_top_n=5)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Which Genes Change the Most

    A heatmap of `cell x gene`.
    """)


@app.cell
def _(np, plt):
    def plot_steering_delta_heatmap(
        xhat_ctrl,
        xhat_ctrl_steered,
        cell_types,
        gene_names,
        genes_pathway,
        pathway_label="interferon genes",
        label_thr=0.5,
        title="Change per Cell and Gene After Steering",
    ):

        delta = xhat_ctrl_steered - xhat_ctrl
        delta_mean_per_gene = delta.mean(axis=0)

        # columns: pathway genes first, then the rest
        mask_pathway = np.isin(gene_names, genes_pathway)
        cols_pathway = np.where(mask_pathway)[0]
        cols_rest = np.where(~mask_pathway)[0]
        cols_genes = np.concatenate([cols_pathway, cols_rest])

        # rows: cells grouped by cell type
        row_cells = np.argsort(cell_types, kind="stable")
        ct_names = cell_types[row_cells]

        fig, ax = plt.subplots(figsize=(16, 8), layout="constrained")
        im = ax.imshow(
            delta[row_cells][:, cols_genes], aspect="auto", cmap="viridis", interpolation="nearest"
        )
        fig.colorbar(im, ax=ax, label="steered − ctrl (decoded log-expression)")

        # separator between gene blocks
        ax.axvline(len(cols_pathway) - 0.5, color="white", ls="-.", lw=1)

        # cell-type blocks on the y-axis
        bounds = np.where(ct_names[1:] != ct_names[:-1])[0] + 1
        for b in bounds:
            ax.axhline(b, color="white", ls="--", lw=1)
        starts = np.concatenate([[0], bounds])
        ends = np.concatenate([bounds, [len(ct_names)]])
        ax.set_yticks((starts + ends) / 2, ct_names[starts])

        # gene-block labels on top
        top = ax.secondary_xaxis("top")
        top.set_xticks(
            [len(cols_pathway) / 2, len(cols_pathway) + len(cols_rest) / 2],
            [f"{pathway_label} ({len(cols_pathway)})", f"other genes ({len(cols_rest)})"],
        )

        # label non-pathway genes whose mean change exceeds the threshold
        mean_in_order = delta_mean_per_gene[cols_genes]
        names_in_order = gene_names[cols_genes]
        hits = np.where(mean_in_order > label_thr)[0]
        hits_other = hits[~np.isin(names_in_order[hits], genes_pathway)]
        ax.set_xticks(hits_other, names_in_order[hits_other], rotation=90)

        ax.set(
            xlabel=f"Genes (other genes labelled if mean steered − ctrl > {label_thr})",
            ylabel="Cell type",
        )
        ax.grid(False)
        fig.suptitle(title, fontsize=16)
        return fig

    return (plot_steering_delta_heatmap,)


@app.cell
def _(
    cell_types,
    gene_names,
    idx_test_ctrl,
    pathways_hallmark,
    plot_steering_delta_heatmap,
    xhat_arr,
    xhat_test_ctrl_steered,
):
    plot_steering_delta_heatmap(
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
    np,
    pathways_hallmark,
    pl,
    xhat_test_ctrl,
    xhat_test_ctrl_steered,
):
    def find_most_steered_genes(
        xhat_ctrl_steered,
        xhat_ctrl,
        gene_names,
        gene_pathway: list[str],
        top_n: int,
    ):

        delta = xhat_ctrl_steered - xhat_ctrl
        is_isg = np.isin(gene_names, gene_pathway)

        df = pl.DataFrame(
            {
                "gene": gene_names,
                "group": np.where(is_isg, "interferon (Hallmark)", "other"),
                "delta_steered": delta.mean(0),
            }
        )

        return (
            df.sort("delta_steered", descending=True)
            .group_by("group", maintain_order=True)
            .head(top_n)
            .with_columns(
                pl.col("delta_steered").rank("ordinal", descending=True).over("group").alias("rank")
            )
        )

    find_most_steered_genes(
        xhat_ctrl_steered=xhat_test_ctrl_steered,
        xhat_ctrl=xhat_test_ctrl,
        gene_names=gene_names,
        gene_pathway=pathways_hallmark["Interferon Alpha Response"],
        top_n=10,
    )


if __name__ == "__main__":
    app.run()
