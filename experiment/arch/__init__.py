# Copyright (c) 2024 ZHU ZiXuan
# SPDX-License-Identifier: MIT

"""Architecture simulation APIs for experiments."""

from .bitlet import (
    bitlet_cycle,
    bitlet_error,
    bitlet_value,
)
from .cigma import (
    cigma_cycle,
    cigma_error,
    cigma_value,
)
from .cigma_sweep import (
    cigma_cycle_sweep_encode,
    cigma_cycle_sweep_window,
    cigma_error_sweep_product_width,
    cigma_error_sweep_segment,
)
from .dwp import (
    dwp_cycle,
    dwp_intra_cycle,
)
from .pragmatic import pragmatic_cycle
from .tactical import tactical_cycle
from .tetris import tetris_cycle

__all__ = [
    # bitlet
    "bitlet_cycle",
    "bitlet_error",
    "bitlet_value",
    # cigma
    "cigma_cycle",
    "cigma_error",
    "cigma_value",
    # cigma sweep
    "cigma_cycle_sweep_encode",
    "cigma_cycle_sweep_window",
    "cigma_error_sweep_product_width",
    "cigma_error_sweep_segment",
    # dwp
    "dwp_cycle",
    "dwp_intra_cycle",
    # pragmatic
    "pragmatic_cycle",
    # tactical
    "tactical_cycle",
    # tetris
    "tetris_cycle",
]
