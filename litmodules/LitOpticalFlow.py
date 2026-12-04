import lightning.pytorch as pl

import torch
import torch.nn as nn

from torchmetrics import MeanMetric


class LitModule(pl.LightningModule):

    def __init__(
        self,
        model: nn.Module,
        optimizer=None,
        criterion=None,
        lr_scheduler=None,
        **kwargs,
    ):
        super().__init__()

        self.save_hyperparameters(
            ignore=[
                "model",
                "optimizer",
                "criterion",
                "lr_scheduler",
            ]
        )

        self.model = model
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler

        if criterion is None:
            raise ValueError("Criterion is required.")

        self.criterion = criterion

        self.val_metrics = nn.ModuleDict({
            name: MeanMetric()
            for name in (
                "epe",
                "epe_clean",
                "epe_final",
                "epe_occ",
                "epe_noc",
                "acc_1px",
                "acc_3px",
                "acc_5px",
            )
        })

    def configure_optimizers(self):

        if self.optimizer is None:
            raise ValueError("Optimizer is None.")

        if self.lr_scheduler is None:
            return self.optimizer

        return {
            "optimizer": self.optimizer,
            "lr_scheduler": {
                "scheduler": self.lr_scheduler,
                "interval": "step",
                "frequency": 1,
                "name": "lr",
            },
        }

    def set_properties_model(self, properties: dict):
        for key, value in properties.items():
            setattr(self.model, key, value)

    def forward(self, img1, img2, return_all=False):

        return self.model(
            img1,
            img2,
            return_all=return_all,
        )

    def _shared_step(self, batch):

        img1 = batch["img1"]
        img2 = batch["img2"]

        target = batch["flow"]
        valid = batch["valid"].bool()

        predictions = self(
            img1,
            img2,
            return_all=True,
        )

        loss = self.criterion(
            predictions,
            target,
            valid,
        )

        return loss, predictions[-1], target, valid

    def training_step(self, batch, batch_idx):

        loss, pred, target, valid = self._shared_step(batch)

        with torch.no_grad():

            epe = torch.linalg.vector_norm(
                pred - target, dim=1
            )

            mean_epe = (
                (epe * valid).sum()
                / valid.sum().clamp_min(1)
            )

        self.log(
            "train_loss",
            loss,
            prog_bar=True,
            on_step=True,
            on_epoch=False,
        )

        self.log(
            "train/epe",
            mean_epe,
            prog_bar=True,
            on_step=True,
            on_epoch=False,
        )

        self.log(
            "lr",
            self.trainer.optimizers[0].param_groups[0]["lr"],
            on_step=True,
            on_epoch=False,
        )

        return loss

    def validation_step(self, batch, batch_idx):

        loss, pred, target, valid = self._shared_step(batch)

        epe = torch.linalg.vector_norm(
            pred - target, dim=1
        )

        occluded = batch["occluded"].bool()

        clean = torch.tensor(
            [x == "clean" for x in batch["rendering"]],
            device=epe.device,
            dtype=torch.bool,
        ).view(-1, 1, 1)

        final = ~clean

        metrics = {
            "epe": (epe, valid),
            "epe_clean": (epe, valid & clean),
            "epe_final": (epe, valid & final),
            "epe_occ": (epe, valid & occluded),
            "epe_noc": (epe, valid & ~occluded),
            "acc_1px": ((epe < 1).float(), valid),
            "acc_3px": ((epe < 3).float(), valid),
            "acc_5px": ((epe < 5).float(), valid),
        }

        for name, (value, mask) in metrics.items():

            self.val_metrics[name].update(
                value,
                weight=mask.float(),
            )

            self.log(
                f"val_{name}",
                self.val_metrics[name],
                on_step=False,
                on_epoch=True,
                prog_bar=name in ("epe", "acc_1px"),
            )

        self.log(
            "average_val_loss",
            loss,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            batch_size=target.shape[0],
        )