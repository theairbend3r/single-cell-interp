import numpy as np
import polars as pl
import seaborn as sns
import matplotlib.pyplot as plt

sns.set_style("darkgrid")


def plot_training_curves(history):
    df_hist = pl.DataFrame(history)

    fig, ax = plt.subplots(figsize=(15, 4))
    ax.plot(df_hist["epoch"], df_hist["train"], label="train")
    ax.plot(df_hist["epoch"], df_hist["val"], label="val")
    ax.set(xlabel="Epoch", ylabel="MSE", title="Model Training Curve")
    ax.legend()

    return fig


def plot_steering_pca(df, split):

    n_cols = 4

    df = df.filter(pl.col("split") == split)
    pdf = df.to_pandas()

    conditions_unique = ["ctrl", "ctrl_steered", "stim"]
    donors_unique = sorted(df["donor"].unique().to_list())
    cell_types_unique = sorted(df["cell_type"].unique().to_list())

    n_rows_celltypes = int(np.ceil(len(cell_types_unique) / n_cols))

    fig = plt.figure(
        figsize=(4 * n_cols, 3.5 * (n_rows_celltypes + 1.3)),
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
    ax_ct = bottom.subplots(
        n_rows_celltypes, n_cols, sharex=True, sharey=True, squeeze=False
    )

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
        f"{title} ({coverage['n_in_model']}/{coverage['n_in_pathway']} genes i n model)",
        fontsize=16,
    )
    return fig


def plot_pathway_delta(df, title, label_top_n=7):
    fig, ax = plt.subplots(figsize=(15, 7), constrained_layout=True)
    ax.scatter(
        df["delta_real"],
        df["delta_steered"],
        s=df["n_in_model"],
        alpha=0.6,
    )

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
    ax.set(
        xlabel="real change (stim − ctrl)",
        ylabel="steered change (steered − ctrl)",
    )

    fig.suptitle(f"{title} (dot size = genes in model)", fontsize=16)

    return fig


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
        delta[row_cells][:, cols_genes],
        aspect="auto",
        cmap="viridis",
        interpolation="nearest",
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
        [
            f"{pathway_label} ({len(cols_pathway)})",
            f"other genes ({len(cols_rest)})",
        ],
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
