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
    hallmark = gseapy.get_library("MSigDB_Hallmark_2020", organism="Human")
    pathway_ifn_alpha = hallmark["Interferon Alpha Response"]
    return adata, pathway_ifn_alpha


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Preprocess Data
    """)


@app.cell
def _(A, np, sc):
    def preprocess(
        adata: sc.AnnData,
        min_cells: int = 10,
        target_sum: float = 1e4,
        n_top_genes: int = 2000,
        batch_key: str = "replicate",
        extra_genes: list[str] | None = None,
    ) -> tuple[sc.AnnData, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ad = adata.copy()
        sc.pp.filter_genes(ad, min_cells=min_cells)
        sc.pp.normalize_total(ad, target_sum=target_sum)
        sc.pp.log1p(ad)
        sc.pp.highly_variable_genes(
            ad, n_top_genes=n_top_genes, batch=A.obs[batch_key]
        )

        gene_mask = ad.var["highly_variable"]
        if extra_genes is not None:
            gene_mask = gene_mask | ad.var_names.isin(extra_genes)

        ad = ad[:, gene_mask].copy()

        gene_names = ad.var_names.to_numpy()
        cell_types = ad.obs["cell_type"].astype(str).to_numpy()
        donors = ad.obs[batch_key].astype(str).to_numpy()
        conditions = ad.obs["label"].astype(str).to_numpy()

        return ad, gene_names, cell_types, donors, conditions

    return (preprocess,)


@app.cell
def _(adata, pathway_ifn_alpha, preprocess):
    ad, gene_names, cell_types, donors, conditions = preprocess(
        adata=adata,
        min_cells=10,
        target_sum=1e4,
        n_top_genes=2000,
        batch_key="replicate",
        extra_genes=pathway_ifn_alpha,
    )
    print(f"(cells, genes) = {ad.shape}")
    print(gene_names.shape, cell_types.shape, donors.shape, conditions.shape)
    return ad, donors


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
    print(f"Number of folds = {len(folds)}")

    fold_id = 0
    print(f"\nFold {fold_id} has the following.")
    train_donors = folds[fold_id]["train"]
    test_donors = folds[fold_id]["test"]
    print(f"train: {train_donors}")
    print(f"test: {test_donors}")


@app.cell
def _(DataLoader, TensorDataset, np, sk):
    def create_dataloaders(
        x_all,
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

        loaders = {
            "train": DataLoader(
                TensorDataset(x_all[train_idx]),
                batch_size=batch_size,
                shuffle=True,
            ),
            "val": DataLoader(
                TensorDataset(x_all[val_idx]),
                batch_size=batch_size,
                shuffle=False,
            ),
            "test": DataLoader(
                TensorDataset(x_all[test_idx]),
                batch_size=batch_size,
                shuffle=False,
            ),
        }

        idx = {
            "trainval": trainval_idx,
            "train": train_idx,
            "val": val_idx,
            "test": test_idx,
        }
        return loaders, idx

    return


@app.cell
def _(
    DataLoader,
    TensorDataset,
    ad,
    np,
    sk,
    test_idx,
    test_replicates,
    torch,
    train_idx,
    train_replicates,
    val_idx,
):
    def create_dataloaders(donors, train_donors, test_donors):
        trainval_idx = np.where(np.isin(donors, train_donors))[0]
        test_idx = np.where(np.isin(donors, test_donors))[0]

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
    ### Pathway activity before and after steering
    """)


@app.cell
def _(
    CELL_TYPES,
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
    def plot_pathway_score(genes_pathway: list, title: str):

        idx_genes = np.where(np.isin(GENE_NAMES, genes_pathway))[0]
        score = lambda x: x[:, idx_genes].mean(axis=1)

        def _make_df(xhat, condition, split, idx):
            return pl.DataFrame(
                {
                    "cell_type": CELL_TYPES[idx],
                    "condition": condition,
                    "split": split,
                    "score": score(xhat),
                }
            )

        df = pl.concat(
            [
                _make_df(xhat_train_ctrl, "ctrl", "train", idx_train_ctrl),
                _make_df(
                    xhat_train_ctrl_steered,
                    "ctrl_steered",
                    "train",
                    idx_train_ctrl,
                ),
                _make_df(xhat_train_stim, "stim", "train", idx_train_stim),
                _make_df(xhat_test_ctrl, "ctrl", "test", idx_test_ctrl),
                _make_df(
                    xhat_test_ctrl_steered,
                    "ctrl_steered",
                    "test",
                    idx_test_ctrl,
                ),
                _make_df(xhat_test_stim, "stim", "test", idx_test_stim),
            ]
        )

        order_ct = sorted(df["cell_type"].unique().to_list())
        fig, axes = plt.subplots(
            2,
            1,
            figsize=(15, 8),
            sharex=True,
            sharey=True,
            layout="constrained",
        )
        for ax, split in zip(axes, ["train", "test"]):
            sns.violinplot(
                df.filter(pl.col("split") == split).to_pandas(),
                x="cell_type",
                y="score",
                hue="condition",
                order=order_ct,
                hue_order=["ctrl", "ctrl_steered", "stim"],
                cut=0,
                inner="quartile",
                ax=ax,
            ).set(title=f"{split.capitalize()} Set", ylabel="score")
        fig.suptitle(f"{title} ({len(idx_genes)} genes)", fontsize=16)
        return fig

    return (plot_pathway_score,)


@app.cell
def _(HALLMARK, plot_pathway_score):
    plot_pathway_score(
        genes_pathway=HALLMARK["Interferon Gamma Response"],
        title="Interferon Gamma Response",
    )


@app.cell
def _(HALLMARK, plot_pathway_score):
    plot_pathway_score(
        genes_pathway=HALLMARK["Oxidative Phosphorylation"],
        title="Oxidative Phosphorylation",
    )


@app.cell
def _(
    GENE_NAMES,
    HALLMARK,
    np,
    pl,
    plt,
    xhat_test_ctrl,
    xhat_test_ctrl_steered,
    xhat_test_stim,
):
    def _(
        skip_pathways_with_less_than_n_genes: int, label_top_n_pathways: int
    ):
        rows = []
        for name, genes in HALLMARK.items():
            idx_g = np.where(np.isin(GENE_NAMES, genes))[0]

            if len(idx_g) < skip_pathways_with_less_than_n_genes:
                continue

            calc_pathway_score = lambda x: x[:, idx_g].mean()
            rows.append(
                {
                    "pathway": name,
                    "n_genes": len(idx_g),
                    "delta_steered": calc_pathway_score(xhat_test_ctrl_steered)
                    - calc_pathway_score(xhat_test_ctrl),
                    "delta_real": calc_pathway_score(xhat_test_stim)
                    - calc_pathway_score(xhat_test_ctrl),
                }
            )

        df = pl.DataFrame(rows).sort("delta_real", descending=True)

        fig, ax = plt.subplots(figsize=(15, 7), constrained_layout=True)

        ax.scatter(
            df["delta_real"],
            df["delta_steered"],
            s=df["n_genes"],
            alpha=0.6,
        )
        for r in df.head(label_top_n_pathways).iter_rows(named=True):
            ax.annotate(
                r["pathway"],
                (r["delta_real"], r["delta_steered"]),
                xytext=(6, 0),
                textcoords="offset points",
            )
        vals = df.select(["delta_real", "delta_steered"]).to_numpy()
        lim = [vals.min(), vals.max()]
        ax.plot(lim, lim, color="gray", ls="--")
        ax.set(
            xlabel="real change (stim − ctrl)",
            ylabel="steered change (steered − ctrl)",
        )
        fig.suptitle(
            "Held-out donor: Hallmark pathways, steered vs real (dot size = number of genes)",
            fontsize=16,
        )

        return fig

    _(skip_pathways_with_less_than_n_genes=25, label_top_n_pathways=7)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Which Genes Change the Most

    A heatmap of `cell x gene`.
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
def _():
    return


@app.cell
def _(GENES_ISG, GENE_NAMES, np, pl, xhat_test_ctrl, xhat_test_ctrl_steered):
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
                pl.col("delta_steered")
                .rank("ordinal", descending=True)
                .over("group")
                .alias("rank")
            )
        )

    find_most_steered_genes(
        xhat_ctrl_steered=xhat_test_ctrl_steered,
        xhat_ctrl=xhat_test_ctrl,
        gene_names=GENE_NAMES,
        gene_pathway=GENES_ISG,
        top_n=10,
    )


if __name__ == "__main__":
    app.run()
