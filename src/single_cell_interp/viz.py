import matplotlib.pyplot as plt
import polars as pl


def plot_training_curves(history):
    df_hist = pl.DataFrame(history)

    fig, ax = plt.subplots(figsize=(15, 4))
    ax.plot(df_hist["epoch"], df_hist["train"], label="train")
    ax.plot(df_hist["epoch"], df_hist["val"], label="val")
    ax.set(xlabel="Epoch", ylabel="MSE", title="Model Training Curve")
    ax.legend()

    return fig
