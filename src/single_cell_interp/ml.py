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

    val_evaluator.run(train_loader)
    print(f"\nTrain MSE: {val_evaluator.state.metrics['loss']:.4f}")

    val_evaluator.run(test_loader)
    print(f"Test MSE: {val_evaluator.state.metrics['loss']:.4f}")

    return model, history


def run_inference(model, x_arr, device):
    x_arr = torch.as_tensor(x_arr, dtype=torch.float32)

    model.eval()
    with torch.no_grad():
        h, xhat = model(x_arr.to(device))

    h = h.cpu().numpy()
    xhat = xhat.cpu().numpy()

    return h, xhat
