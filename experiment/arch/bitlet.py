# Copyright (c) 2024 ZHU ZiXuan
# SPDX-License-Identifier: MIT

"""Bitlet architecture configuration and simulation APIs."""

from dataclasses import dataclass

import torch
from torch import Tensor

from cigmasim import (
    BFLOAT16,
    FLOAT16,
    FLOAT32,
    ArrayCountingConfig,
    CycleCountingConfig,
    Encoding,
    ExponentAlignConfig,
    FloatAlignMethod,
    FloatDataWrap,
    FloatFormat,
    InternalPrecisionConfig,
    PEMappingOrder,
    PEProcessingStrategy,
    QuantDataWrap,
    QuantFormat,
    RoundingMode,
    compile_kwargs,
    cycle_simulator_float_float,
    cycle_simulator_quant_quant,
    validate_and_prepare,
    value_simulator_float_float,
)

# --- architecture base parameters ---


_a_encode = Encoding.TWOS_COMPLEMENT
_w_encode = Encoding.TWOS_COMPLEMENT

_enable_value_skip = False
_cycle_method = PEProcessingStrategy.W_BIT_PARALLEL
_mapping_order = PEMappingOrder.STRIP

_align_method = FloatAlignMethod.SHIFT_WEIGHT
_align_max_shift = -1

_float_rounding_mode = RoundingMode.FULL_TO_ZERO


# --- architecture base API ---


@torch.compile(**compile_kwargs)
def bitlet_cycle_quant_quant(
    a: Tensor,
    a_fmt: QuantFormat,
    wt: Tensor,
    w_fmt: QuantFormat,
    *,
    segment_len: int,
    lane_count: int,
    window_size: int,
    array_config: ArrayCountingConfig,
    w_encode: Encoding = _w_encode,
    enable_value_skip: bool = _enable_value_skip,
) -> Tensor:
    """Estimate Bitlet cycle count for quantized GEMM."""
    cycle_config = CycleCountingConfig(
        a_encode=_a_encode,
        w_encode=w_encode,
        enable_value_skip=enable_value_skip,
        method=_cycle_method,
        mapping_order=_mapping_order,
        lane_count=lane_count,
        window_size=window_size,
    )

    return cycle_simulator_quant_quant(
        a=QuantDataWrap.from_value(a, a_fmt),
        wt=QuantDataWrap.from_value(wt, w_fmt),
        segment_len=segment_len,
        cycle_config=cycle_config,
        array_config=array_config,
    )


@torch.compile(**compile_kwargs)
def bitlet_cycle_float_float(
    a: Tensor,
    a_fmt: FloatFormat,
    wt: Tensor,
    w_fmt: FloatFormat,
    *,
    segment_len: int,
    lane_count: int,
    window_size: int,
    array_config: ArrayCountingConfig,
    w_encode: Encoding = _w_encode,
    enable_value_skip: bool = _enable_value_skip,
    max_shift: int = _align_max_shift,
) -> Tensor:
    """Estimate Bitlet cycle count for floating-point GEMM."""
    align_config = ExponentAlignConfig(
        method=_align_method,
        max_shift=max_shift,
    )
    cycle_config = CycleCountingConfig(
        a_encode=_a_encode,
        w_encode=w_encode,
        enable_value_skip=enable_value_skip,
        method=_cycle_method,
        mapping_order=_mapping_order,
        lane_count=lane_count,
        window_size=window_size,
    )

    return cycle_simulator_float_float(
        a=FloatDataWrap.from_value(a, a_fmt),
        wt=FloatDataWrap.from_value(wt, w_fmt),
        segment_len=segment_len,
        align_config=align_config,
        cycle_config=cycle_config,
        array_config=array_config,
    )


@torch.compile(**compile_kwargs)
def bitlet_value_float_float(
    a: Tensor,
    a_fmt: FloatFormat,
    wt: Tensor,
    w_fmt: FloatFormat,
    *,
    segment_len: int,
    max_shift: int = _align_max_shift,
) -> Tensor:
    """Simulate Bitlet floating-point GEMM output."""
    align_config = ExponentAlignConfig(
        method=_align_method,
        max_shift=max_shift,
    )
    value_config = InternalPrecisionConfig(
        rounding_mode=_float_rounding_mode,
    )

    result = value_simulator_float_float(
        a=FloatDataWrap.from_value(a, a_fmt),
        wt=FloatDataWrap.from_value(wt, w_fmt),
        segment_len=segment_len,
        align_config=align_config,
        value_config=value_config,
    )

    return result.payload


@torch.compile(**compile_kwargs)
def bitlet_error_float_float(
    a: Tensor,
    a_fmt: FloatFormat,
    wt: Tensor,
    w_fmt: FloatFormat,
    *,
    segment_len: int,
    max_shift: int = _align_max_shift,
) -> Tensor:
    """Compute ULP error for Bitlet floating-point GEMM."""
    a_wrap = FloatDataWrap.from_value(a, a_fmt)
    wt_wrap = FloatDataWrap.from_value(wt, w_fmt)

    # Compute golden reference
    a_val = a_wrap.to_value()
    w_val = wt_wrap.to_value().transpose(-1, -2)
    golden_val = torch.matmul(a_val.to(torch.float64), w_val.to(torch.float64)).to(a_fmt.value_dtype)
    golden = FloatDataWrap.from_value(golden_val, a_fmt)

    # Compute simulated result
    align_config = ExponentAlignConfig(
        method=_align_method,
        max_shift=max_shift,
    )
    value_config = InternalPrecisionConfig(
        rounding_mode=_float_rounding_mode,
    )
    result = value_simulator_float_float(
        a=a_wrap,
        wt=wt_wrap,
        segment_len=segment_len,
        align_config=align_config,
        value_config=value_config,
    )

    # Compute ULP error
    ref_mapped = golden.sign_value * golden.unsigned_field
    sim_mapped = result.sign_value * result.unsigned_field
    ulp = (ref_mapped.to(torch.int64) - sim_mapped.to(torch.int64)).abs()

    return ulp


# --- data specific parameters ---


@dataclass(frozen=True)
class _DataConfig:
    """Data-type-specific hardware parameters."""

    segment_len: int
    window_size: int
    lane_mult: int


_data_configs: dict[tuple[FloatFormat | int, FloatFormat | int], _DataConfig] = {
    (8, 8): _DataConfig(segment_len=64, window_size=64, lane_mult=4),
    (16, 16): _DataConfig(segment_len=64, window_size=64, lane_mult=2),
    (BFLOAT16, BFLOAT16): _DataConfig(segment_len=64, window_size=64, lane_mult=1),
    (FLOAT16, FLOAT16): _DataConfig(segment_len=64, window_size=64, lane_mult=1),
    (FLOAT32, FLOAT32): _DataConfig(segment_len=64, window_size=64, lane_mult=1),
}


# --- top API ---


def bitlet_cycle(
    a: Tensor,
    wt: Tensor,
    *,
    a_fmt: FloatFormat | QuantFormat,
    w_fmt: FloatFormat | QuantFormat,
    array_config: ArrayCountingConfig,
) -> Tensor:
    """Dispatch Bitlet cycle simulation by `a_fmt`/`w_fmt`."""
    a, wt = validate_and_prepare(a, wt)

    if isinstance(a_fmt, QuantFormat) and isinstance(w_fmt, QuantFormat):
        cfg = _data_configs[(a_fmt.bits, w_fmt.bits)]

        return bitlet_cycle_quant_quant(
            a,
            a_fmt,
            wt,
            w_fmt,
            segment_len=cfg.segment_len,
            lane_count=_w_encode.get_digits(w_fmt.bits) * cfg.lane_mult,
            window_size=cfg.window_size,
            array_config=array_config,
        ).clone()

    if isinstance(a_fmt, FloatFormat) and isinstance(w_fmt, FloatFormat):
        cfg = _data_configs[(a_fmt, w_fmt)]

        return bitlet_cycle_float_float(
            a,
            a_fmt,
            wt,
            w_fmt,
            segment_len=cfg.segment_len,
            lane_count=_w_encode.get_digits(2 + w_fmt.mantissa_bits) * cfg.lane_mult,
            window_size=cfg.window_size,
            array_config=array_config,
        ).clone()

    raise TypeError(f"Incompatible format combination: ({a_fmt!r}, {w_fmt!r})")


def bitlet_value(
    a: Tensor,
    wt: Tensor,
    *,
    a_fmt: FloatFormat,
    w_fmt: FloatFormat,
) -> Tensor:
    """Dispatch Bitlet value simulation by `a_fmt`/`w_fmt`."""
    a, wt = validate_and_prepare(a, wt)

    if isinstance(a_fmt, FloatFormat) and isinstance(w_fmt, FloatFormat):
        cfg = _data_configs[(a_fmt, w_fmt)]

        return bitlet_value_float_float(
            a,
            a_fmt,
            wt,
            w_fmt,
            segment_len=cfg.segment_len,
        ).clone()

    raise TypeError(f"Incompatible format combination: ({a_fmt!r}, {w_fmt!r})")


def bitlet_error(
    a: Tensor,
    wt: Tensor,
    *,
    a_fmt: FloatFormat,
    w_fmt: FloatFormat,
) -> Tensor:
    """Dispatch Bitlet error simulation by `a_fmt`/`w_fmt`."""
    a, wt = validate_and_prepare(a, wt)

    if isinstance(a_fmt, FloatFormat) and isinstance(w_fmt, FloatFormat):
        cfg = _data_configs[(a_fmt, w_fmt)]

        return bitlet_error_float_float(
            a,
            a_fmt,
            wt,
            w_fmt,
            segment_len=cfg.segment_len,
        ).clone()

    raise TypeError(f"Incompatible format combination: ({a_fmt!r}, {w_fmt!r})")
