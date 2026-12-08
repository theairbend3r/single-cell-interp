import torch
import numpy as np
import polars as pl
import sklearn as sk
import seaborn as sns


def split_idx_by_condition(idx, conditions):
    is_ctrl = conditions[idx] == "ctrl"
    is_stim = conditions[idx] == "stim"

    idx_ctrl = idx[is_ctrl]
    idx_stim = idx[is_stim]

    return (idx_ctrl, idx_stim)


def steer_and_reconstruct(h, direction, alpha, model, device):
    # steer latent emb
    h_steered = h + (alpha * direction)

    # reconstruct cells from steered latent emb
    with torch.no_grad():
        xhat_steered = (
            model.dec(torch.as_tensor(h_steered, device=device)).cpu().numpy()
        )

    return h_steered, xhat_steered


def create_pca_df(h_arr, h_steered, split_idx, cell_types, donors, seed):

    pca = sk.decomposition.PCA(n_components=2, random_state=seed).fit(h_arr)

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


def create_pathway_delta_df(
    xhat_ctrl,
    xhat_ctrl_steered,
    xhat_stim,
    pathways,
    gene_names,
    min_genes=25,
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
