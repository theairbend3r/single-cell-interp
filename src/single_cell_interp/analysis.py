import torch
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
