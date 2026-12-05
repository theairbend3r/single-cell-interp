import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Exploratory Analysis

    How does a single-cell autoencoder represent the interferon response?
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

    sns.set_style("darkgrid")
    return gseapy, mo, np, pertpy, pl, plt, sns, sp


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


if __name__ == "__main__":
    app.run()
