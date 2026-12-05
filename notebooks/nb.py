import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # How does a single-cell autoencoder represent the interferon response?
    """)


@app.cell
def _():
    import marimo as mo

    import itertools

    import gseapy
    import pertpy.data
    import scanpy as sc

    import numpy as np
    import sklearn as sk
    import scipy as sp
    import polars as pl

    import matplotlib.pyplot as plt
    import seaborn as sns

    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader
    from ignite.metrics import Accuracy, Loss
    from ignite.handlers import EarlyStopping
    from ignite.engine import (
        Engine,
        Events,
        create_supervised_trainer,
        create_supervised_evaluator,
    )

    sns.set_style("darkgrid")
    return (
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
        sp,
        torch,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Exploratory Analysis
    """)


@app.cell
def _(pertpy):
    adata = pertpy.data.kang_2018()
    adata.var_names_make_unique()
    return (adata,)


@app.cell
def _(adata, pl):
    df_obs = pl.from_pandas(adata.obs.reset_index())
    df_obs.head()
    return (df_obs,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Is the study design balanced?
    """)


@app.cell(hide_code=True)
def _(df_obs, plt, sns):
    def _():
        fig, axes = plt.subplot_mosaic(
            """
            abc
            ddd
            """,
            figsize=(15, 8),
            sharex=False,
            sharey=False,
            constrained_layout=True,
        )
        sns.countplot(data=df_obs.to_pandas(), x="label", ax=axes["a"])

        sns.countplot(
            data=df_obs.to_pandas(), y="cell_type", hue="label", ax=axes["b"]
        ).tick_params(axis="x", labelrotation=45)

        sns.countplot(
            data=df_obs.to_pandas(), y="replicate", hue="label", ax=axes["c"]
        )

        sns.countplot(
            data=df_obs.to_pandas(),
            x="replicate",
            hue="cell_type",
            ax=axes["d"],
        )

        fig.suptitle("Is the Study Design Balanced?")

        return fig

    _()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Quality control
    """)


@app.cell(hide_code=True)
def _(df_obs, plt, sns):
    def _():
        fig, axes = plt.subplot_mosaic(
            """
            ab
            cc
            """,
            figsize=(15, 8),
            sharex=False,
            sharey=False,
            constrained_layout=True,
        )

        sns.violinplot(
            data=df_obs.to_pandas(),
            y="nCount_RNA",
            x="cell_type",
            hue="label",
            log_scale=True,
            split=True,
            inner="quartile",
            ax=axes["a"],
        ).set(
            title="number of detected mRNA molecules across all genes in a cell"
        )
        axes["a"].tick_params(axis="x", labelrotation=45)

        sns.violinplot(
            data=df_obs.to_pandas(),
            y="nFeature_RNA",
            x="cell_type",
            log_scale=True,
            hue="label",
            split=True,
            inner="quartile",
            ax=axes["b"],
        ).set(
            title="number of genes with at least one detected mRNA molecule in a cell"
        )
        axes["b"].tick_params(axis="x", labelrotation=45)

        sns.scatterplot(
            data=df_obs.to_pandas(),
            x="nCount_RNA",
            y="nFeature_RNA",
            hue="cell_type",
            s=10,
            linewidth=0,
            alpha=0.5,
            ax=axes["c"],
        )
        axes["c"].set(xscale="log", yscale="log")

        return fig

    _()


@app.cell
def _(np, pl, sp):
    def get_gene_contrib(X, gene_names):
        total_molecules_per_cell = np.asarray(X.sum(axis=1)).ravel()
        gene_contrib = sp.sparse.diags(1 / total_molecules_per_cell) @ X
        avg_gene_contrib = np.asarray(gene_contrib.mean(axis=0)).ravel()

        df_avg_gene_contrib = (
            pl.DataFrame(
                {
                    "gene": gene_names,
                    "avg_pct_per_cell": avg_gene_contrib * 100,
                }
            )
            .sort("avg_pct_per_cell", descending=True)
            .with_columns(
                pl.col("avg_pct_per_cell").cum_sum().alias("cum_pct")
            )
        )

        return df_avg_gene_contrib

    return (get_gene_contrib,)


@app.cell
def _(adata, get_gene_contrib):
    df_gc = get_gene_contrib(X=adata.X, gene_names=adata.var_names)
    df_gc
    return (df_gc,)


@app.cell(hide_code=True)
def _(df_gc, plt, sns):
    def _():
        fig, axes = plt.subplot_mosaic(
            """
        ab
        """,
            figsize=(15, 6),
            constrained_layout=True,
        )

        top = df_gc.head(30).to_pandas()

        sns.barplot(
            data=top, y="gene", x="avg_pct_per_cell", ax=axes["a"]
        ).set(
            title="Top 30 genes: avg % of a cell's molecules",
            xlabel="avg % per cell",
            ylabel="",
        )

        df_cum = df_gc.with_row_index("num_genes", offset=1).to_pandas()
        ax = axes["b"]
        sns.lineplot(data=df_cum, x="num_genes", y="cum_pct", ax=ax).set(
            title="Cumulative % of molecules by gene rank"
        )

        for thr in [50, 80, 90]:
            n = int((df_cum["cum_pct"] < thr).sum()) + 1
            ax.axhline(thr, ls="--", c="grey", lw=0.7)
            ax.plot(n, thr, "o", c="C3")
            ax.annotate(
                f"{n} genes ({thr}%)",
                (n, thr),
                xytext=(5, -12),
                textcoords="offset points",
            )

        return fig

    _()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Interferon Alpha Response genes
    """)


@app.cell
def _(gseapy):
    hallmark = gseapy.get_library("MSigDB_Hallmark_2020", organism="Human")
    GENES_ISG = hallmark["Interferon Alpha Response"]
    GENES_ISG
    return (GENES_ISG,)


@app.cell
def _():
    # msigdb = gseapy.Msigdb().get_gmt(category="c2.all", dbver="2023.2.Hs")
    # genes_HKP = msigdb["HSIAO_HOUSEKEEPING_GENES"]
    # genes_HKP
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Preprocess Data
    """)


@app.cell
def _(GENES_ISG, adata, sc):
    ad = adata.copy()
    ad.layers["counts"] = ad.X.copy()
    sc.pp.filter_genes(ad, min_cells=10)
    sc.pp.normalize_total(ad, target_sum=1e4)
    sc.pp.log1p(ad)
    sc.pp.highly_variable_genes(ad, n_top_genes=2000, batch_key="replicate")

    gene_mask = ad.var["highly_variable"] | ad.var_names.isin(GENES_ISG)
    ad = ad[:, gene_mask].copy()

    GENE_NAMES = ad.var_names.to_numpy()
    CELL_TYPES = adata.obs["cell_type"].astype(str).to_numpy()
    DONORS = adata.obs["replicate"].astype(str).to_numpy()

    print(ad.shape)
    return CELL_TYPES, DONORS, GENE_NAMES, ad


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Deep Learning
    """)


@app.cell
def _(ad, itertools):
    def make_traintest_replicates(replicates, n_test=1):
        reps = sorted(replicates)
        return [
            {"test": list(test), "train": [r for r in reps if r not in test]}
            for test in itertools.combinations(reps, n_test)
        ]

    folds = make_traintest_replicates(
        replicates=ad.obs["replicate"].unique().tolist(), n_test=1
    )
    train_replicates = folds[0]["train"]
    test_replicates = folds[0]["test"]

    train_replicates, test_replicates
    return test_replicates, train_replicates


@app.cell
def _(
    DataLoader,
    TensorDataset,
    ad,
    np,
    sk,
    test_replicates,
    torch,
    train_replicates,
):
    replicates = ad.obs["replicate"].astype(str).to_numpy()
    trainval_idx = np.where(np.isin(replicates, train_replicates))[0]
    test_idx = np.where(np.isin(replicates, test_replicates))[0]

    strata = (
        ad.obs["replicate"].astype(str) + "_" + ad.obs["label"].astype(str)
    ).to_numpy()
    train_idx, val_idx = sk.model_selection.train_test_split(
        trainval_idx,
        test_size=0.1,
        random_state=99,
        stratify=strata[trainval_idx],
    )

    x_all = torch.tensor(ad.X.toarray(), dtype=torch.float32)
    x_train = x_all[train_idx]
    x_val = x_all[val_idx]
    x_test = x_all[test_idx]

    loader_train = DataLoader(
        TensorDataset(x_train), batch_size=1024, shuffle=True
    )
    loader_val = DataLoader(
        TensorDataset(x_val), batch_size=1024, shuffle=False
    )
    loader_test = DataLoader(
        TensorDataset(x_test), batch_size=1024, shuffle=False
    )

    print(
        f"train: {len(train_idx)} cells | val: {len(val_idx)} cells | test: {len(test_idx)} cells"
    )

    print(
        f"train/val donors: {sorted(train_replicates)}\ntest donors: {sorted(test_replicates)}"
    )
    return (
        loader_test,
        loader_train,
        loader_val,
        test_idx,
        trainval_idx,
        x_all,
        x_train,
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
def _(AutoEncoder, nn, torch, x_train):
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    model = AutoEncoder(
        n_genes=x_train.shape[1],
        n_hidden_1=256,
        n_hidden_2=100,
        n_latent=32,
    ).to(device)

    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    return criterion, device, model, optimiser


@app.cell
def _(
    EarlyStopping,
    Engine,
    Events,
    Loss,
    criterion,
    device,
    loader_train,
    loader_val,
    model,
    optimiser,
    torch,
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

    trainer = Engine(train_step)
    train_evaluator = Engine(eval_step)
    val_evaluator = Engine(eval_step)

    Loss(criterion).attach(train_evaluator, "loss")
    Loss(criterion).attach(val_evaluator, "loss")

    history = []

    def score_function(engine):
        return -engine.state.metrics["loss"]

    early_stop = EarlyStopping(
        patience=20, score_function=score_function, trainer=trainer
    )

    val_evaluator.add_event_handler(Events.COMPLETED, early_stop)

    @trainer.on(Events.EPOCH_COMPLETED)
    def log_results(engine):
        train_evaluator.run(loader_train)
        val_evaluator.run(loader_val)
        tr = train_evaluator.state.metrics["loss"]
        va = val_evaluator.state.metrics["loss"]
        history.append({"epoch": engine.state.epoch, "train": tr, "val": va})

        if engine.state.epoch % 10 == 0:
            print(
                f"Epoch {engine.state.epoch:3d} | train MSE {tr:.4f} | val MSE {va:.4f}"
            )

    return history, trainer, val_evaluator


@app.cell
def _(loader_train, trainer):
    trainer.run(loader_train, max_epochs=50)


@app.cell
def _(history, pl, plt):
    df_hist = pl.DataFrame(history)

    fig, ax = plt.subplots(figsize=(15, 4))
    ax.plot(df_hist["epoch"], df_hist["train"], label="train")
    ax.plot(df_hist["epoch"], df_hist["val"], label="val")
    ax.set(xlabel="epoch", ylabel="MSE", title="Model training curve")
    ax.legend()


@app.cell
def _(loader_test, loader_train, val_evaluator):
    val_evaluator.run(loader_train)
    print(f"train MSE: {val_evaluator.state.metrics['loss']:.4f}")

    val_evaluator.run(loader_test)
    print(
        f"test MSE for held-out donor: {val_evaluator.state.metrics['loss']:.4f}"
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Analysis
    """)


@app.cell
def _(ad, device, model, np, test_idx, torch, trainval_idx, x_all):
    model.eval()
    with torch.no_grad():
        h_all, xhat_all = model(x_all.to(device))
        h_all = h_all.cpu().numpy()
        xhat_all = xhat_all.cpu().numpy()

    labels = ad.obs["label"].astype(str).to_numpy()
    stim_idx = np.where(labels == "stim")[0]
    ctrl_idx = np.where(labels == "ctrl")[0]

    idx_train_stim = np.intersect1d(trainval_idx, stim_idx)
    idx_train_ctrl = np.intersect1d(trainval_idx, ctrl_idx)
    idx_test_stim = np.intersect1d(test_idx, stim_idx)
    idx_test_ctrl = np.intersect1d(test_idx, ctrl_idx)

    h_train_stim = h_all[idx_train_stim]
    h_train_ctrl = h_all[idx_train_ctrl]
    h_test_stim = h_all[idx_test_stim]
    h_test_ctrl = h_all[idx_test_ctrl]

    xhat_train_stim = xhat_all[idx_train_stim]
    xhat_train_ctrl = xhat_all[idx_train_ctrl]
    xhat_test_stim = xhat_all[idx_test_stim]
    xhat_test_ctrl = xhat_all[idx_test_ctrl]

    print(
        "h (latent vectors encoded from cells)\n"
        f"train: {len(h_train_stim)} stim, {len(h_train_ctrl)} ctrl\n"
        f"test: {len(h_test_stim)} stim, {len(h_test_ctrl)} ctrl"
    )

    print(
        "\nxhat (cells reconstructed from latent vectors)\n"
        f"train: {len(xhat_train_stim)} stim, {len(xhat_train_ctrl)} ctrl\n"
        f"test: {len(xhat_test_stim)} stim, {len(xhat_test_ctrl)} ctrl"
    )

    # Get the interferon direction from training donors.
    v = h_train_stim.mean(0) - h_train_ctrl.mean(0)

    # Steer the latent vector of each cell by the average interferon direction.
    h_train_ctrl_steered = h_train_ctrl + v
    h_test_ctrl_steered = h_test_ctrl + v

    # Reconstruct cells from steered latent spaces
    with torch.no_grad():
        xhat_train_ctrl_steered = (
            model.dec(torch.tensor(h_train_ctrl_steered, device=device))
            .cpu()
            .numpy()
        )
        xhat_test_ctrl_steered = (
            model.dec(torch.tensor(h_test_ctrl_steered, device=device))
            .cpu()
            .numpy()
        )

    print(
        "\nxhat (control cells reconstructed from steered latent vectors)\n"
        f"train: {len(xhat_train_ctrl_steered)} ctrl steered\n"
        f"test: {len(xhat_test_ctrl_steered)} ctrl steered"
    )
    return (
        h_all,
        h_test_ctrl_steered,
        h_train_ctrl_steered,
        idx_test_ctrl,
        idx_test_stim,
        idx_train_ctrl,
        idx_train_stim,
        xhat_test_ctrl,
        xhat_test_ctrl_steered,
        xhat_test_stim,
        xhat_train_ctrl,
        xhat_train_ctrl_steered,
        xhat_train_stim,
    )


@app.cell
def _(pl, sk):
    def create_analysis_df(
        cell_types,
        donors,
        h_all,
        h_train_ctrl_steered,
        h_test_ctrl_steered,
        idx_train_ctrl,
        idx_train_stim,
        idx_test_ctrl,
        idx_test_stim,
    ):

        def _create_df(pca_coords, condition, split, cell_types, donors):
            return pl.DataFrame(
                {
                    "pc1": pca_coords[:, 0],
                    "pc2": pca_coords[:, 1],
                    "condition": condition,
                    "split": split,
                    "cell_type": cell_types,
                    "donor": donors,
                }
            )

        pca = sk.decomposition.PCA(n_components=2).fit(h_all)
        p_all = pca.transform(h_all)

        df = pl.concat(
            [
                _create_df(
                    p_all[idx_train_ctrl],
                    "ctrl",
                    "train",
                    cell_types[idx_train_ctrl],
                    donors[idx_train_ctrl],
                ),
                _create_df(
                    p_all[idx_train_stim],
                    "stim",
                    "train",
                    cell_types[idx_train_stim],
                    donors[idx_train_stim],
                ),
                _create_df(
                    pca.transform(h_train_ctrl_steered),
                    "ctrl_steered",
                    "train",
                    cell_types[idx_train_ctrl],
                    donors[idx_train_ctrl],
                ),
                _create_df(
                    p_all[idx_test_ctrl],
                    "ctrl",
                    "test",
                    cell_types[idx_test_ctrl],
                    donors[idx_test_ctrl],
                ),
                _create_df(
                    p_all[idx_test_stim],
                    "stim",
                    "test",
                    cell_types[idx_test_stim],
                    donors[idx_test_stim],
                ),
                _create_df(
                    pca.transform(h_test_ctrl_steered),
                    "ctrl_steered",
                    "test",
                    cell_types[idx_test_ctrl],
                    donors[idx_test_ctrl],
                ),
            ]
        )

        return df

    return (create_analysis_df,)


@app.cell
def _(
    CELL_TYPES,
    DONORS,
    create_analysis_df,
    h_all,
    h_test_ctrl_steered,
    h_train_ctrl_steered,
    idx_test_ctrl,
    idx_test_stim,
    idx_train_ctrl,
    idx_train_stim,
):
    df_pca = create_analysis_df(
        cell_types=CELL_TYPES,
        donors=DONORS,
        h_all=h_all,
        h_train_ctrl_steered=h_train_ctrl_steered,
        h_test_ctrl_steered=h_test_ctrl_steered,
        idx_train_ctrl=idx_train_ctrl,
        idx_train_stim=idx_train_stim,
        idx_test_ctrl=idx_test_ctrl,
        idx_test_stim=idx_test_stim,
    )
    return (df_pca,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Control cells after steering with interferon
    """)


@app.cell(expand_output=True)
def _(df_pca, pl, plt, sns):
    def _():
        df = df_pca

        fig, axes = plt.subplots(
            2,
            3,
            figsize=(15, 10),
            sharex=True,
            sharey=True,
            layout="constrained",
        )

        col_titles = ["Condition", "Cell Type", "Donor"]
        row_titles = ["Train", "Test"]
        bold = dict(xycoords="axes fraction", fontsize=14, fontweight="bold")

        for ax, title in zip(axes[0], col_titles):
            ax.annotate(
                title, xy=(0.5, 1.15), ha="center", va="bottom", **bold
            )

        for ax, title in zip(axes[:, 0], row_titles):
            ax.annotate(
                title,
                xy=(-0.3, 0.5),
                ha="left",
                va="center",
                **bold,
            )

        ## === figures
        hue_orders = {
            col: sorted(df[col].unique().to_list())
            for col in ["condition", "cell_type", "donor"]
        }
        palettes = {
            col: dict(zip(order, sns.color_palette("tab10", len(order))))
            for col, order in hue_orders.items()
        }

        for row, split in enumerate(["train", "test"]):
            df_split = df.filter(pl.col("split") == split).to_pandas()
            for col, hue in enumerate(["condition", "cell_type", "donor"]):
                hue_present = [
                    lvl for lvl in hue_orders[hue] if lvl in set(df_split[hue])
                ]
                sns.scatterplot(
                    data=df_split,
                    x="pc1",
                    y="pc2",
                    hue=hue,
                    hue_order=hue_present,
                    palette=palettes[hue],
                    s=3,
                    alpha=0.5,
                    linewidth=0,
                    ax=axes[row, col],
                )
        # ==

        for ax in axes.flat:
            ax.legend(
                markerscale=5,
                ncol=3,
                prop={"size": 8, "weight": "bold"},
                loc="lower center",
                bbox_to_anchor=(0.5, 0.99),
                frameon=False,
            )

        fig.suptitle("Latent Space Steering", fontsize=16, x=0.54)

        return fig

    _()


@app.cell(expand_output=True)
def _(df_pca, pl, plt, sns):
    def _():
        df = df_pca
        df = df.filter(pl.col("split") == "test")

        cell_types = sorted(df["cell_type"].unique().to_list())
        conditions = ["ctrl", "ctrl_steered", "stim"]

        fig, axes = plt.subplots(
            2,
            4,
            figsize=(14, 8),
            sharex=True,
            sharey=True,
            layout="constrained",
        )
        for ax, ct in zip(axes.flat, cell_types):
            # all cells in light grey as context
            ax.scatter(df["pc1"], df["pc2"], s=1, c="lightgrey")

            # colour only a specific cell type
            d = df.filter(pl.col("cell_type") == ct)
            sns.scatterplot(
                d.to_pandas(),
                x="pc1",
                y="pc2",
                hue="condition",
                hue_order=conditions,
                s=4,
                alpha=0.7,
                linewidth=0,
                ax=ax,
            )
            ax.set(title=ct)
            ax.legend(markerscale=5)

        fig.suptitle(
            "Latent Space Steering on Test Donor by Cell Type",
            fontsize=16,
        )
        return fig

    _()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Average expression of the Interferon genes in each cell


    > REPLACE WITH AVERAGE SCORE FOR DIFFERENT PATHWAYS INSTEAD
    """)


@app.cell
def _(
    CELL_TYPES,
    GENES_ISG,
    GENE_NAMES,
    idx_test_ctrl,
    idx_test_stim,
    idx_train_ctrl,
    idx_train_stim,
    np,
    pl,
    plt,
    sns,
    xhat_test_ctrl,
    xhat_test_ctrl_steered,
    xhat_test_stim,
    xhat_train_ctrl,
    xhat_train_ctrl_steered,
    xhat_train_stim,
):
    def _():
        genes_ISG_idx = np.where(np.isin(GENE_NAMES, GENES_ISG))[0]
        calc_ifn_score = lambda x: x[:, genes_ISG_idx].mean(axis=1)

        def _make_df(xhat, condition, split, cell_types, idx):
            return pl.DataFrame(
                {
                    "cell_type": cell_types[idx],
                    "condition": condition,
                    "split": split,
                    "ifn_score": calc_ifn_score(xhat),
                }
            )

        df = pl.concat(
            [
                _make_df(
                    xhat_train_ctrl,
                    "ctrl",
                    "train",
                    CELL_TYPES,
                    idx_train_ctrl,
                ),
                _make_df(
                    xhat_train_ctrl_steered,
                    "ctrl_steered",
                    "train",
                    CELL_TYPES,
                    idx_train_ctrl,
                ),
                _make_df(
                    xhat_train_stim,
                    "stim",
                    "train",
                    CELL_TYPES,
                    idx_train_stim,
                ),
                _make_df(
                    xhat_test_ctrl,
                    "ctrl",
                    "test",
                    CELL_TYPES,
                    idx_test_ctrl,
                ),
                _make_df(
                    xhat_test_ctrl_steered,
                    "ctrl_steered",
                    "test",
                    CELL_TYPES,
                    idx_test_ctrl,
                ),
                _make_df(
                    xhat_test_stim,
                    "stim",
                    "test",
                    CELL_TYPES,
                    idx_test_stim,
                ),
            ]
        )

        fig, axes = plt.subplots(
            2,
            1,
            figsize=(15, 8),
            sharex=True,
            sharey=True,
            layout="constrained",
        )

        order_celltypes = sorted(df["cell_type"].unique().to_list())
        sns.violinplot(
            data=df.filter(pl.col("split") == "train").to_pandas(),
            x="cell_type",
            y="ifn_score",
            hue="condition",
            order=order_celltypes,
            hue_order=["ctrl", "ctrl_steered", "stim"],
            cut=0,
            inner="quartile",
            ax=axes[0],
        ).set(title="Train Set")

        sns.violinplot(
            data=df.filter(pl.col("split") == "test").to_pandas(),
            x="cell_type",
            y="ifn_score",
            hue="condition",
            order=order_celltypes,
            hue_order=["ctrl", "ctrl_steered", "stim"],
            cut=0,
            inner="quartile",
            ax=axes[1],
        ).set(title="Test Set")

        fig.suptitle("Interferon Score", fontsize=16)

        return fig

    _()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### heatmap of `cell x gene`
    """)


@app.cell
def _(
    CELL_TYPES,
    GENES_ISG,
    GENE_NAMES,
    idx_test_ctrl,
    np,
    plt,
    xhat_test_ctrl,
    xhat_test_ctrl_steered,
):
    def _():
        mask_isg = np.isin(GENE_NAMES, GENES_ISG)

        delta = xhat_test_ctrl_steered - xhat_test_ctrl
        delta_mean_per_gene = np.mean(delta, axis=0)

        # cols (genes)
        cols_isg = np.where(mask_isg)[0]
        cols_rest = np.where(~mask_isg)[0]
        cols_genes = np.concat([cols_isg, cols_rest])

        # rows (cells grouped by cell type)
        ct = CELL_TYPES[idx_test_ctrl]
        row_cells = np.argsort(ct, kind="stable")
        ct_names = ct[row_cells]

        heatmap_matrix = delta[row_cells][:, cols_genes]

        fig, ax = plt.subplots(figsize=(16, 8), layout="constrained")
        im = ax.imshow(
            heatmap_matrix,
            aspect="auto",
            cmap="viridis",
            interpolation="nearest",
        )
        fig.colorbar(
            im, ax=ax, label="steered − ctrl (decoded log-expression)"
        )

        ax.axvline(len(cols_isg) - 0.5, color="white", ls="-.", lw=1)

        # add cell types blocks on y-axis
        bounds = np.where(ct_names[1:] != ct_names[:-1])[0] + 1
        for b in bounds:
            ax.axhline(b, color="white", ls="--", lw=1)
        starts = np.concatenate([[0], bounds])
        ends = np.concatenate([bounds, [len(ct_names)]])
        ax.set_yticks((starts + ends) / 2, ct_names[starts])

        # add gene blocks
        top = ax.secondary_xaxis("top")
        top.set_xticks(
            [len(cols_isg) / 2, len(cols_isg) + len(cols_rest) / 2],
            [
                f"interferon genes ({len(cols_isg)})",
                f"other genes ({len(cols_rest)})",
            ],
        )

        # label genes whose mean change exceeds a threshold
        thr = 0.5
        mean_in_order = delta_mean_per_gene[cols_genes]
        names_in_order = GENE_NAMES[cols_genes]
        hits = np.where(mean_in_order > thr)[0]
        hits_without_isg = hits[~np.isin(names_in_order[hits], GENES_ISG)]
        ax.set_xticks(
            hits_without_isg,
            names_in_order[hits_without_isg],
            rotation=90,
        )

        ax.set_xlabel(
            f"Genes. Labels available for 'other genes' if $steered - ctrl > {thr}$"
        )
        ax.set_ylabel(f"Cell Types")

        ax.grid(False)
        fig.suptitle(
            "Test Set: Change per Cell and Gene After Interferon Steering",
            fontsize=16,
        )

        return fig

    _()


@app.cell
def _(GENES_ISG, GENE_NAMES, np, pl, xhat_test_ctrl, xhat_test_ctrl_steered):
    def _():
        top_n = 10

        delta = xhat_test_ctrl_steered - xhat_test_ctrl
        is_isg = np.isin(GENE_NAMES, GENES_ISG)

        df = pl.DataFrame(
            {
                "gene": GENE_NAMES,
                "group": np.where(is_isg, "interferon (Hallmark)", "other"),
                "delta_steered": delta.mean(0),
            }
        )

        return (
            df.sort("delta_steered", descending=True)
            .group_by("group", maintain_order=True)
            .head(top_n)
            .with_columns(
                pl.col("delta_steered")
                .rank("ordinal", descending=True)
                .over("group")
                .alias("rank")
            )
        )

    _()


if __name__ == "__main__":
    app.run()
