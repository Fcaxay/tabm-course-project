"""
Model factories: MLP baseline and official TabM.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as functional


class MLPBaseline(nn.Module):
    """
    A conventional MLP baseline sharing TabM's width, depth and dropout.
    """

    def __init__(
        self,
        n_num_features: int,
        cat_cardinalities: list[int],
        d_out: int,
        *,
        n_blocks: int = 3,
        d_block: int = 512,
        dropout: float = 0.1,
    ) -> None:
        """
        Initialize the object.

        Args:
            n_num_features: Input parameter.
            cat_cardinalities: Input parameter.
            d_out: Input parameter.
            n_blocks: Input parameter.
            d_block: Input parameter.
            dropout: Input parameter.
        """
        super().__init__()
        self.cat_cardinalities = list(cat_cardinalities)
        d_in = n_num_features + sum(self.cat_cardinalities)
        layers: list[nn.Module] = []
        for block in range(n_blocks):
            in_features = d_in if block == 0 else d_block
            layers.extend(
                [
                    nn.Linear(in_features, d_block),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(d_block, d_out)

    def forward(
        self, x_num: torch.Tensor | None, x_cat: torch.Tensor | None = None
    ) -> torch.Tensor:
        """
        Return logits/regression outputs from numerical and categorical
        features.

        Args:
            x_num: Input parameter.
            x_cat: Input parameter.

        Returns:
            Result of the operation.

        Raises:
            ValueError: Raised when the operation cannot proceed.
        """
        parts: list[torch.Tensor] = []
        if x_num is not None and x_num.shape[1] > 0:
            parts.append(x_num)
        if x_cat is not None and self.cat_cardinalities:
            parts.extend(
                functional.one_hot(
                    x_cat[:, index], num_classes=cardinality
                ).float()
                for index, cardinality in enumerate(self.cat_cardinalities)
            )
        if not parts:
            raise ValueError(
                "Model received neither numerical nor categorical features"
            )
        features = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]
        return self.head(self.backbone(features))


def make_model(
    model_name: str,
    *,
    n_num_features: int,
    cat_cardinalities: list[int],
    d_out: int,
    n_blocks: int,
    d_block: int,
    dropout: float,
    k: int = 1,
) -> nn.Module:
    """
    Create the requested neural model.

    Args:
        model_name: Input parameter.
        n_num_features: Input parameter.
        cat_cardinalities: Input parameter.
        d_out: Input parameter.
        n_blocks: Input parameter.
        d_block: Input parameter.
        dropout: Input parameter.
        k: Number of TabM ensemble members.

    Returns:
        Result of the operation.

    Raises:
        ValueError: Raised when the operation cannot proceed.
    """
    if model_name == "mlp":
        return MLPBaseline(
            n_num_features=n_num_features,
            cat_cardinalities=cat_cardinalities,
            d_out=d_out,
            n_blocks=n_blocks,
            d_block=d_block,
            dropout=dropout,
        )
    if model_name == "tabm":
        from tabm import TabM

        return TabM.make(
            n_num_features=n_num_features,
            cat_cardinalities=list(cat_cardinalities),
            d_out=d_out,
            num_embeddings=None,
            n_blocks=n_blocks,
            d_block=d_block,
            dropout=dropout,
            k=k,
            arch_type="tabm",
        )
    raise ValueError(f"Unknown neural model: {model_name}")


def count_parameters(model: nn.Module) -> int:
    """
    Number of trainable parameters.

    Args:
        model: Model name or model object.

    Returns:
        Integer result.
    """
    return int(
        sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        )
    )
