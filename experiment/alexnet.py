# Copyright (c) 2024 ZHOU XiaoLong
# SPDX-License-Identifier: MIT

"""AlexNet command-line entry for simulation profiling."""

import torch
import torchvision.models as models
from torch import nn

from .cnn import run_cnn_experiment
from .common import WEIGHTS_DIR

_MODEL_NAME = "torchvision.models/alexnet"


def _load_model(device: torch.device) -> tuple[nn.Module, nn.Module]:
    """Load pretrained AlexNet and its image transforms."""
    torch.hub.set_dir(str(WEIGHTS_DIR))
    weights = models.AlexNet_Weights.IMAGENET1K_V1
    model = models.alexnet(weights=weights).to(device).eval()
    transform = weights.transforms()
    return model, transform


def main() -> None:
    """Run AlexNet profiling experiment."""
    run_cnn_experiment(_MODEL_NAME, _load_model)


if __name__ == "__main__":
    main()
