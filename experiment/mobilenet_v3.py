# Copyright (c) 2024 ZHOU XiaoLong
# SPDX-License-Identifier: MIT

"""MobileNet-V3-Large command-line entry for simulation profiling."""

import torch
import torchvision.models as models
from torch import nn

from .cnn import run_cnn_experiment
from .common import WEIGHTS_DIR

_MODEL_NAME = "torchvision.models/mobilenet_v3_large"


def _load_model(device: torch.device) -> tuple[nn.Module, nn.Module]:
    """Load pretrained MobileNet-V3-Large and its image transforms."""
    torch.hub.set_dir(str(WEIGHTS_DIR))
    weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V1
    model = models.mobilenet_v3_large(weights=weights).to(device).eval()
    transform = weights.transforms()
    return model, transform


def main() -> None:
    """Run MobileNet-V3-Large profiling experiment."""
    run_cnn_experiment(_MODEL_NAME, _load_model)


if __name__ == "__main__":
    main()
