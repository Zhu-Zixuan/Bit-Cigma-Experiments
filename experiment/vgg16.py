# Copyright (c) 2024 ZHOU XiaoLong and ZHU ZiXuan
# SPDX-License-Identifier: MIT

"""VGG16 command-line entry for simulation profiling."""

import torch
import torchvision.models as models
from torch import nn

from .cnn import run_cnn_experiment
from .common import WEIGHTS_DIR
from .profiler import ChunkConfig

_MODEL_NAME = "torchvision.models/vgg16"
_CHUNK_CONFIGS: dict[str, ChunkConfig] = {
    "features.2": ChunkConfig(a_chunk_dim=-2, a_chunk_size=49 * 512),
    "features.7": ChunkConfig(a_chunk_dim=-2, a_chunk_size=49 * 128),
    "features.12": ChunkConfig(a_chunk_dim=-2, a_chunk_size=49 * 32),
    "features.14": ChunkConfig(a_chunk_dim=-2, a_chunk_size=49 * 32),
    "features.19": ChunkConfig(a_chunk_dim=-2, a_chunk_size=49 * 8),
    "features.21": ChunkConfig(a_chunk_dim=-2, a_chunk_size=49 * 8),
}


def _load_model(device: torch.device) -> tuple[nn.Module, nn.Module]:
    """Load pretrained VGG16 and its image transforms."""
    torch.hub.set_dir(str(WEIGHTS_DIR))
    weights = models.VGG16_Weights.IMAGENET1K_V1
    model = models.vgg16(weights=weights).to(device).eval()
    transform = weights.transforms()
    return model, transform


def main() -> None:
    """Run VGG16 profiling experiment."""
    run_cnn_experiment(_MODEL_NAME, _load_model, chunk_configs=_CHUNK_CONFIGS)


if __name__ == "__main__":
    main()
