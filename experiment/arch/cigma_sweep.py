# Copyright (c) 2024 ZHU ZiXuan
# SPDX-License-Identifier: MIT

"""CIGMA architecture parameter sweep simulation functions."""

import torch
import torch._dynamo
from torch import Tensor

from cigmasim import (
    BFLOAT16,
    FLOAT16,
    FLOAT32,
    ArrayCountingConfig,
    Encoding,
    FloatFormat,
    QuantFormat,
    validate_and_prepare,
)

from .cigma import (
    _data_configs,
    _w_encode,
    cigma_cycle_float_float,
    cigma_cycle_quant_quant,
    cigma_error_float_float,
)

# --- sweep API ---


def cigma_cycle_sweep_encode(
    a: Tensor,
    wt: Tensor,
    *,
    a_fmt: FloatFormat | QuantFormat,
    w_fmt: FloatFormat | QuantFormat,
    array_config: ArrayCountingConfig,
) -> list[tuple[str, Tensor]]:
    """Sweep w_encode across all encoding schemes."""
    torch._dynamo.config.cache_size_limit = 32

    _all_encodings = (
        Encoding.TWOS_COMPLEMENT,
        Encoding.SIGN_MAGNITUDE,
        Encoding.BOOTH_RADIX2,
        Encoding.BOOTH_RADIX4,
        Encoding.CSD_CANONICAL,
        Encoding.CSD_COMPACT,
    )

    outputs: list[tuple[str, Tensor]] = []

    a, wt = validate_and_prepare(a, wt)

    if isinstance(a_fmt, QuantFormat) and isinstance(w_fmt, QuantFormat):
        cfg = _data_configs[(a_fmt.bits, w_fmt.bits)]

        for w_encode in _all_encodings:
            cycles = cigma_cycle_quant_quant(
                a,
                a_fmt,
                wt,
                w_fmt,
                segment_len=cfg.segment_len,
                lane_count=cfg.lane_count,
                window_size=w_encode.get_digits(w_fmt.bits) * cfg.window_mult,
                array_config=array_config,
                w_encode=w_encode,
            ).clone()

            outputs.append((w_encode.name, cycles))

    elif isinstance(a_fmt, FloatFormat) and isinstance(w_fmt, FloatFormat):
        cfg = _data_configs[(a_fmt, w_fmt)]

        for w_encode in _all_encodings:
            cycles = cigma_cycle_float_float(
                a,
                a_fmt,
                wt,
                w_fmt,
                segment_len=cfg.segment_len,
                lane_count=cfg.lane_count,
                window_size=w_encode.get_digits(2 + w_fmt.mantissa_bits) * cfg.window_mult,
                array_config=array_config,
                w_encode=w_encode,
            ).clone()

            outputs.append((w_encode.name, cycles))

    else:
        raise TypeError(f"Incompatible format combination: ({a_fmt}, {w_fmt})")

    return outputs


def cigma_cycle_sweep_window(
    a: Tensor,
    wt: Tensor,
    *,
    a_fmt: FloatFormat | QuantFormat,
    w_fmt: FloatFormat | QuantFormat,
    array_config: ArrayCountingConfig,
) -> list[tuple[str, Tensor]]:
    """Sweep window_size across multipliers [1, 2, 4, 8, 15, 32, 64, 128, 0].

    window_size = data_width * multiplier, where 0 means unlimited.

    Args:
        a: Activation tensor.
        wt: Weight tensor.
        a_fmt: Activation format.
        w_fmt: Weight format.
        array_config: Array configuration.

    Returns:
        SweepResult with labels and cycle tensors for each window size.

    """
    torch._dynamo.config.cache_size_limit = 48

    _window_multipliers = (1, 2, 4, 8, 15, 32, 64, 128, 0)

    outputs: list[tuple[str, Tensor]] = []

    a, wt = validate_and_prepare(a, wt)

    if isinstance(a_fmt, QuantFormat) and isinstance(w_fmt, QuantFormat):
        cfg = _data_configs[(a_fmt.bits, w_fmt.bits)]
        w_digits = _w_encode.get_digits(w_fmt.bits)

        for mult in _window_multipliers:
            window_size = w_digits * mult if mult > 0 else 0
            label = f"{w_digits}*{mult}={window_size}" if mult > 0 else "unlimited"

            cycles = cigma_cycle_quant_quant(
                a,
                a_fmt,
                wt,
                w_fmt,
                segment_len=cfg.segment_len,
                lane_count=cfg.lane_count,
                window_size=window_size,
                array_config=array_config,
            ).clone()

            outputs.append((label, cycles))

    elif isinstance(a_fmt, FloatFormat) and isinstance(w_fmt, FloatFormat):
        cfg = _data_configs[(a_fmt, w_fmt)]
        w_digits = _w_encode.get_digits(2 + w_fmt.mantissa_bits)

        for mult in _window_multipliers:
            window_size = w_digits * mult if mult > 0 else 0
            label = f"{w_digits}*{mult}={window_size}" if mult > 0 else "unlimited"

            cycles = cigma_cycle_float_float(
                a,
                a_fmt,
                wt,
                w_fmt,
                segment_len=cfg.segment_len,
                lane_count=cfg.lane_count,
                window_size=window_size,
                array_config=array_config,
            ).clone()

            outputs.append((label, cycles))

    else:
        raise TypeError(f"Incompatible format combination: ({a_fmt}, {w_fmt})")

    return outputs


def cigma_error_sweep_product_width(
    a: Tensor,
    wt: Tensor,
    *,
    a_fmt: FloatFormat,
    w_fmt: FloatFormat,
) -> list[tuple[str, Tensor]]:
    """Sweep product_width parameter and compute ULP errors.

    For FP16: [27, ..., 37], BF16: [26, ..., 36], FP32: [47, ..., 57].

    Args:
        a: Activation tensor.
        wt: Weight tensor.
        a_fmt: Activation floating-point format.
        w_fmt: Weight floating-point format.

    Returns:
        List of (label, ulp_error_tensor) for each product width.

    """
    torch._dynamo.config.cache_size_limit = 64

    _product_width_range = {
        (FLOAT16, FLOAT16): tuple(range(23, 39)),  # [27, ..., 37]
        (BFLOAT16, BFLOAT16): tuple(range(20, 36)),  # [26, ..., 36]
        (FLOAT32, FLOAT32): tuple(range(37, 53)),  # [47, ..., 57]
    }

    outputs: list[tuple[str, Tensor]] = []

    a, wt = validate_and_prepare(a, wt)

    if isinstance(a_fmt, FloatFormat) and isinstance(w_fmt, FloatFormat):
        cfg = _data_configs[(a_fmt, w_fmt)]

        for pw in _product_width_range[(a_fmt, w_fmt)]:
            product_frac = pw - 3

            errors = cigma_error_float_float(
                a,
                a_fmt,
                wt,
                w_fmt,
                segment_len=cfg.segment_len,
                product_frac=product_frac,
            ).clone()

            outputs.append((f"pw={pw}", errors))

    return outputs


def cigma_error_sweep_segment(
    a: Tensor,
    wt: Tensor,
    *,
    a_fmt: FloatFormat,
    w_fmt: FloatFormat,
) -> list[tuple[str, Tensor]]:
    """Sweep segment_size with two product_width values and compute ULP errors.

    segment_size = lane_count * multiplier, where 0 means unlimited.
    Multipliers: [1, 2, 4, 8, 15, 32, 64, 0].
    For each format, two product_widths are used (see _get_segment_sweep_product_widths).

    Args:
        a: Activation tensor.
        wt: Weight tensor.
        a_fmt: Activation floating-point format.
        w_fmt: Weight floating-point format.

    Returns:
        List of (label, ulp_error_tensor) for each configuration.

    """
    torch._dynamo.config.cache_size_limit = 32

    _segment_size_multipliers = (1, 2, 4, 8, 16, 32, 64, 0)

    _product_width_range = {
        (FLOAT16, FLOAT16): tuple(range(30, 33)),
        (BFLOAT16, BFLOAT16): tuple(range(26, 29)),
        (FLOAT32, FLOAT32): tuple(range(42, 45)),
    }

    outputs: list[tuple[str, Tensor]] = []

    a, wt = validate_and_prepare(a, wt)

    if isinstance(a_fmt, FloatFormat) and isinstance(w_fmt, FloatFormat):
        cfg = _data_configs[(a_fmt, w_fmt)]

        for pw in _product_width_range[(a_fmt, w_fmt)]:
            product_frac = pw - 3

            for mult in _segment_size_multipliers:
                segment_len = cfg.lane_count * mult if 0 < mult <= a.size(-1) else a.size(-1)
                label = f"seg={cfg.lane_count}*{mult},pw={pw}" if mult > 0 else f"seg=unlimited,pw={pw}"

                errors = cigma_error_float_float(
                    a,
                    a_fmt,
                    wt,
                    w_fmt,
                    segment_len=segment_len,
                    product_frac=product_frac,
                ).clone()

                outputs.append((label, errors))

    return outputs
