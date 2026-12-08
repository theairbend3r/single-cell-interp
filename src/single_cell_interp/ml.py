import os
import random

import numpy as np
import sklearn as sk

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


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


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

    strata = np.char.add(np.char.add(donors.astype(str), "_"), conditions.astype(str))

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

    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(x_train), batch_size=batch_size, shuffle=True, generator=g
    )
    val_loader = DataLoader(
        TensorDataset(x_val), batch_size=batch_size, shuffle=False, generator=g
    )
    test_loader = DataLoader(
        TensorDataset(x_test), batch_size=batch_size, shuffle=False, generator=g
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


def mlp_block(n_in, n_out, dropout):
    return nn.Sequential(
        nn.Linear(n_in, n_out), nn.LayerNorm(n_out), nn.GELU(), nn.Dropout(dropout)
    )


class AutoEncoder(nn.Module):
    def __init__(
        self, n_genes, n_latent=32, n_hidden=(512, 256), dropout=0.1, input_dropout=0.1
    ):
        super().__init__()
        self.input_dropout = nn.Dropout(input_dropout)

        enc, d = [], n_genes
        for h in n_hidden:
            enc.append(mlp_block(d, h, dropout))
            d = h
        self.enc = nn.Sequential(*enc, nn.Linear(d, n_latent))

        dec, d = [], n_latent
        for h in reversed(n_hidden):
            dec.append(mlp_block(d, h, dropout))
            d = h
        self.dec_nonlinear = nn.Sequential(*dec, nn.Linear(d, n_genes))
        self.dec_linear = nn.Linear(n_latent, n_genes)

    def dec(self, h):
        return self.dec_linear(h) + self.dec_nonlinear(h)

    def forward(self, x):
        h = self.enc(self.input_dropout(x))
        xhat = self.dec(h)

        return h, xhat


def run_training(
    model,
    optimiser,
    criterion,
    train_loader,
    val_loader,
    test_loader,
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
        history.append({"epoch": engine.state.epoch, "train": tr, "val": va})

        if engine.state.epoch % 10 == 0:
            print(
                f"Epoch {engine.state.epoch:3d} | train MSE {tr:.4f} | val MSE {va:.4f}"
            )

    trainer.run(train_loader, max_epochs=epochs)

    final_evaluator = Engine(eval_step)
    Loss(criterion).attach(final_evaluator, "loss")

    final_evaluator.run(train_loader)
    print(f"\nTrain MSE: {final_evaluator.state.metrics['loss']:.4f}")

    final_evaluator.run(test_loader)
    print(f"Test MSE: {final_evaluator.state.metrics['loss']:.4f}")

    return model, history


def run_inference(model, x_arr, device):
    x_arr = torch.as_tensor(x_arr, dtype=torch.float32)

    model.eval()
    with torch.no_grad():
        h, xhat = model(x_arr.to(device))

    h = h.cpu().numpy()
    xhat = xhat.cpu().numpy()

    return h, xhat
