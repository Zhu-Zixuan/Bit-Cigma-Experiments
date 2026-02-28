# Copyright (c) 2024 ZHU ZiXuan
# SPDX-License-Identifier: MIT

"""Pragmatic architecture configuration and simulation APIs."""

from dataclasses import dataclass

import torch
from torch import Tensor

from cigmasim import (
    ArrayCountingConfig,
    CycleCountingConfig,
    Encoding,
    PEMappingOrder,
    PEProcessingStrategy,
    QuantDataWrap,
    QuantFormat,
    compile_kwargs,
    cycle_simulator_quant_quant,
    validate_and_prepare,
)

# --- architecture base parameters ---


_a_encode = Encoding.BOOTH_RADIX4
_w_encode = Encoding.TWOS_COMPLEMENT

_enable_value_skip = False
_cycle_method = PEProcessingStrategy.W_BIT_SERIAL
_mapping_order = PEMappingOrder.STRIP


# --- architecture base API ---


@torch.compile(**compile_kwargs)
def pragmatic_cycle_quant_quant(
    a: Tensor,
    a_fmt: QuantFormat,
    wt: Tensor,
    w_fmt: QuantFormat,
    *,
    segment_len: int,
    lane_count: int,
    window_size: int,
    array_config: ArrayCountingConfig,
) -> Tensor:
    """Estimate Pragmatic cycle count for quantized GEMM."""
    # --- swap operand roles ---
    cycle_config = CycleCountingConfig(
        a_encode=_w_encode,
        w_encode=_a_encode,
        enable_value_skip=_enable_value_skip,
        method=_cycle_method,
        mapping_order=_mapping_order,
        lane_count=lane_count,
        window_size=window_size,
    )

    return cycle_simulator_quant_quant(
        a=QuantDataWrap.from_value(wt, w_fmt),
        wt=QuantDataWrap.from_value(a, a_fmt),
        segment_len=segment_len,
        cycle_config=cycle_config,
        array_config=array_config,
    )


# --- data specific parameters ---


@dataclass(frozen=True)
class _DataConfig:
    """Data-type-specific hardware parameters."""

    segment_len: int
    window_size: int
    lane_count: int


_data_configs: dict[tuple[int, int], _DataConfig] = {
    (16, 16): _DataConfig(segment_len=64, window_size=64, lane_count=16),
}


# --- top API ---


def pragmatic_cycle(
    a: Tensor,
    wt: Tensor,
    *,
    a_fmt: QuantFormat,
    w_fmt: QuantFormat,
    array_config: ArrayCountingConfig,
) -> Tensor:
    """Dispatch Pragmatic cycle simulation by `a_fmt`/`w_fmt`."""
    a, wt = validate_and_prepare(a, wt)

    if isinstance(a_fmt, QuantFormat) and isinstance(w_fmt, QuantFormat):
        cfg = _data_configs[(a_fmt.bits, w_fmt.bits)]

        return pragmatic_cycle_quant_quant(
            a,
            a_fmt,
            wt,
            w_fmt,
            segment_len=cfg.segment_len,
            lane_count=cfg.lane_count,
            window_size=cfg.window_size,
            array_config=array_config,
        ).clone()

    raise TypeError(f"Incompatible format combination: ({a_fmt}, {w_fmt})")
