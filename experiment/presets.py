# Copyright (c) 2024 ZHU ZiXuan
# SPDX-License-Identifier: MIT

"""Architecture preset factories for experiments."""

from collections.abc import Callable
from typing import Literal

from cigmasim import (
    BFLOAT16,
    FLOAT16,
    FLOAT32,
    ArrayCountingConfig,
    ArraySchedulingMethod,
    FloatFormat,
    QuantFormat,
)

from .arch import (
    bitlet_cycle,
    bitlet_error,
    cigma_cycle,
    cigma_cycle_sweep_encode,
    cigma_cycle_sweep_window,
    cigma_error,
    cigma_error_sweep_product_width,
    cigma_error_sweep_segment,
    dwp_cycle,
    dwp_intra_cycle,
    pragmatic_cycle,
    tactical_cycle,
    tetris_cycle,
)

# --- defaults ---

DEFAULT_ARRAY_CONFIG = ArrayCountingConfig(
    method=ArraySchedulingMethod.VECTOR_PARALLEL_SEGMENT_SERIAL,
    a_size=1,
    w_size=1,
)

I16Q12 = QuantFormat(bits=16, frac=12)

# --- data type mapping ---

DataTypeStr = Literal["i16q12", "fp16", "bf16", "fp32"]


def resolve_data_format(data_type_str: str) -> FloatFormat | QuantFormat:
    """Resolve data type string to QuantFormat or FloatFormat."""
    _data_type_map: dict[str, FloatFormat | QuantFormat] = {
        "i16q12": I16Q12,
        "fp16": FLOAT16,
        "bf16": BFLOAT16,
        "fp32": FLOAT32,
    }
    fmt = _data_type_map.get(data_type_str)
    if fmt is None:
        raise ValueError(f"Unknown data type: {data_type_str}")
    return fmt


# --- registries ---


CYCLE_SIM_REGISTRY: dict[str, Callable] = {
    "cigma": cigma_cycle,
    "bitlet": bitlet_cycle,
    "tetris": tetris_cycle,
    "dwp": dwp_cycle,
    "dwp_intra": dwp_intra_cycle,
    "pragmatic": pragmatic_cycle,
    "tactical": tactical_cycle,
}


ERROR_SIM_REGISTRY: dict[str, Callable] = {
    "cigma": cigma_error,
    "bitlet": bitlet_error,
}


CYCLE_SWEEP_REGISTRY: dict[str, Callable] = {
    "encode": cigma_cycle_sweep_encode,
    "window": cigma_cycle_sweep_window,
}

ERROR_SWEEP_REGISTRY: dict[str, Callable] = {
    "product_width": cigma_error_sweep_product_width,
    "segment": cigma_error_sweep_segment,
}
