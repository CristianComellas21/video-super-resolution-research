import torch
import torch.nn as nn


class Criterion(nn.Module):

    def __init__(self, gamma: float = 0.8):
        super().__init__()

        if not 0 < gamma <= 1:
            raise ValueError("gamma must be in (0, 1].")

        self.gamma = gamma

    def forward(
        self,
        predictions: torch.Tensor | list[torch.Tensor],
        target: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:

        if isinstance(predictions, torch.Tensor):
            predictions = [predictions]

        n_predictions = len(predictions)

        if n_predictions == 0:
            raise ValueError("No flow predictions provided.")

        mask = valid[:, None].float()
        denominator = (2 * mask.sum()).clamp_min(1)

        loss = target.new_zeros(())

        for i, pred in enumerate(predictions):

            weight = self.gamma ** (n_predictions - i - 1)

            error = (pred - target).abs()

            loss = loss + weight * (
                (error * mask).sum() / denominator
            )

        return loss