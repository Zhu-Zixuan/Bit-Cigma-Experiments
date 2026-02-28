# Copyright (c) 2024 ZHU ZiXuan and ZHOU XiaoLong
# SPDX-License-Identifier: MIT

"""Extract matrix multiplication from nn.Module."""

import torch.nn as nn
from torch import Tensor


def extract_linear(module: nn.Linear, x: Tensor) -> tuple[Tensor, Tensor]:
    """Convert `nn.Linear` input/weight to batched GEMM operands."""
    b = x.shape[0]
    k = x.shape[-1]
    m = x[0].numel() // k

    a = x.reshape(b, m, k)
    wt = module.weight.detach().unsqueeze(0).expand(b, -1, -1)

    a = a.contiguous()
    wt = wt.contiguous()
    return a, wt


def extract_conv2d(module: nn.Conv2d, x: Tensor) -> tuple[Tensor, Tensor]:
    """Convert `nn.Conv2d` input/weight to batched GEMM operands."""
    b = x.shape[0]
    g = module.groups
    c_out = module.out_channels
    c_in_per_g = module.in_channels // g
    kh, kw = module.kernel_size
    k = c_in_per_g * kh * kw
    n = c_out // g

    padding = module.padding
    if not isinstance(padding, tuple):
        msg = f"nn.functional.unfold requires tuple padding, got {padding!r}"
        raise TypeError(msg)

    # shape: [b, g*k, m]
    x_unfolded = nn.functional.unfold(
        x,
        kernel_size=module.kernel_size,
        dilation=module.dilation,
        padding=padding,
        stride=module.stride,
    )
    m = x_unfolded.shape[-1]

    # [b, g, k, m] -> permute -> [b*g, m, k]
    a = x_unfolded.reshape(b, g, k, m).permute(0, 1, 3, 2).reshape(b * g, m, k)

    # [c_out, c_in/g, kh, kw] -> [g, n, k] -> expand -> [b*g, n, k]
    wt = module.weight.detach().reshape(g, n, k)
    wt = wt.unsqueeze(0).expand(b, -1, -1, -1).reshape(b * g, n, k)

    a = a.contiguous()
    wt = wt.contiguous()
    return a, wt
