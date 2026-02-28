# Copyright (c) 2024 ZHU ZiXuan and ZHOU XiaoLong
# SPDX-License-Identifier: MIT

"""Hook-based GEMM profiler for cycle counting and accuracy evaluation."""

import logging
from collections import OrderedDict
from collections.abc import Callable, Iterator
from fnmatch import fnmatch
from functools import partial
from typing import NamedTuple

import torch
import torch.nn as nn
from torch import Tensor

from cigmasim import ArrayCountingConfig, FloatFormat, QuantFormat

from .extract import extract_conv2d, extract_linear
from .statistic import LayerResult, accuracy_summary, speedup_summary

logger = logging.getLogger("Profiler")


CycleFn = Callable[[Tensor, Tensor], Tensor | list[tuple[str, Tensor]]]
ErrorFn = Callable[[Tensor, Tensor], Tensor | list[tuple[str, Tensor]]]


class ChunkConfig(NamedTuple):
    """Chunking strategy for one GEMM layer.

    Each field pair controls chunking along one matrix dimension.
    Set `*_chunk_dim` to `None` to skip chunking for that matrix.

    Attributes:
        a_chunk_dim: Dimension to split `a` along, or `None`.
        a_chunk_size: Max elements per `a` chunk along `a_chunk_dim`.
        wt_chunk_dim: Dimension to split `wt` along, or `None`.
        wt_chunk_size: Max elements per `wt` chunk along `wt_chunk_dim`.

    """

    a_chunk_dim: int | None = None
    a_chunk_size: int = 0

    wt_chunk_dim: int | None = None
    wt_chunk_size: int = 0


class Profiler:
    """Hook-based profiler for PyTorch models."""

    def __init__(
        self,
        arch: str,
        a_fmt: FloatFormat | QuantFormat,
        w_fmt: FloatFormat | QuantFormat,
        array_config: ArrayCountingConfig,
        *,
        sim_cycle: bool = False,
        sim_value: bool = False,
        sweep_mode: str | None = None,
        chunk_configs: dict[str, ChunkConfig] | None = None,
    ) -> None:
        """Initialize profiler.

        Args:
            arch: Architecture name (e.g., 'cigma', 'bitlet').
            a_fmt: Activation format.
            w_fmt: Weight format.
            array_config: Array configuration for cycle simulation.
            sim_cycle: Whether to simulate cycle counts.
            sim_value: Whether to simulate value metrics.
            sweep_mode: Sweep mode for parameter sweeping (e.g., 'encode', 'product_width').
            chunk_configs: Optional per-layer chunk settings.

        """
        # Avoid circular import
        from experiment.presets import (
            CYCLE_SIM_REGISTRY,
            CYCLE_SWEEP_REGISTRY,
            ERROR_SIM_REGISTRY,
            ERROR_SWEEP_REGISTRY,
        )

        self.arch = arch
        self.a_fmt = a_fmt
        self.w_fmt = w_fmt
        self.array_config = array_config
        self.sweep_mode = sweep_mode

        # Build cycle function
        self.cycle_fn: CycleFn | None = None
        if sim_cycle:
            if sweep_mode in CYCLE_SWEEP_REGISTRY:
                fn = CYCLE_SWEEP_REGISTRY[sweep_mode]
                self.cycle_fn = partial(fn, a_fmt=a_fmt, w_fmt=w_fmt, array_config=array_config)
            elif arch in CYCLE_SIM_REGISTRY:
                fn = CYCLE_SIM_REGISTRY[arch]
                self.cycle_fn = partial(fn, a_fmt=a_fmt, w_fmt=w_fmt, array_config=array_config)

        # Build error function
        self.error_fn: ErrorFn | None = None
        if sim_value:
            if sweep_mode in ERROR_SWEEP_REGISTRY:
                fn = ERROR_SWEEP_REGISTRY[sweep_mode]
                self.error_fn = partial(fn, a_fmt=a_fmt, w_fmt=w_fmt)
            elif arch in ERROR_SIM_REGISTRY:
                fn = ERROR_SIM_REGISTRY[arch]
                self.error_fn = partial(fn, a_fmt=a_fmt, w_fmt=w_fmt)

        self.chunk_configs: dict[str, ChunkConfig] = chunk_configs or {}
        self.results: OrderedDict[str, list[LayerResult]] = OrderedDict()
        self._hooks: list[torch.utils.hooks.RemovableHandle] = []

    @property
    def arch_name(self) -> str:
        """Return formatted architecture name for display."""
        fmt_name = getattr(self.a_fmt, "name", str(self.a_fmt))
        return f"{self.arch} - {fmt_name}"

    def register(self, model: nn.Module) -> None:
        """Register forward hooks on target layers."""
        self.remove_hooks()

        for name, module in model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                h = module.register_forward_hook(self._make_hook(name))
                self._hooks.append(h)

        logger.debug("Registered %d hooks", len(self._hooks))

    def _make_hook(self, layer_name: str) -> Callable:
        def hook(
            module: nn.Module,
            inputs: tuple[Tensor, ...],
            output: Tensor,
        ) -> None:
            x = inputs[0].detach()
            if isinstance(module, nn.Linear):
                a, wt = extract_linear(module, x)
            elif isinstance(module, nn.Conv2d):
                a, wt = extract_conv2d(module, x)
            else:
                return
            layer_type = type(module).__name__

            # --- profile chunks ---

            for a_chunk, wt_chunk in self._iter_chunks(layer_name, a, wt):
                self._log_tensor_shape(layer_name, layer_type, a_chunk, wt_chunk)
                self._profile_cycle(layer_name, layer_type, a_chunk, wt_chunk)
                self._profile_value(layer_name, layer_type, a_chunk, wt_chunk)

        return hook

    def remove_hooks(self) -> None:
        """Remove all registered forward hooks."""
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def reset(self) -> None:
        """Clear all accumulated per-layer statistics."""
        self.results.clear()

    # --- chunk helpers ---

    def _find_chunk_config(self, name: str) -> ChunkConfig | None:
        """Resolve chunk config by exact-name or glob-pattern match."""
        cfg = self.chunk_configs.get(name)
        if cfg is not None:
            return cfg
        for pattern, cfg in self.chunk_configs.items():
            if fnmatch(name, pattern):
                return cfg
        return None

    @staticmethod
    def _iter_dim(
        tensor: Tensor,
        chunk_dim: int | None,
        chunk_size: int,
    ) -> Iterator[Tensor]:
        """Iterate tensor slices along one dimension."""
        if chunk_dim is None or chunk_size <= 0:
            yield tensor
            return
        dim = chunk_dim % tensor.ndim
        size = tensor.shape[dim]
        for start in range(0, size, chunk_size):
            yield tensor.narrow(dim, start, min(chunk_size, size - start))

    def _iter_chunks(
        self,
        layer_name: str,
        a: Tensor,
        wt: Tensor,
    ) -> Iterator[tuple[Tensor, Tensor]]:
        """Yield `(a_chunk, wt_chunk)` pairs for one layer call."""
        cfg = self._find_chunk_config(layer_name)
        if cfg is None:
            yield a, wt
            return

        logger.debug(
            "[chunk] %s | a: dim=%s chunk=%d | wt: dim=%s chunk=%d",
            layer_name,
            cfg.a_chunk_dim,
            cfg.a_chunk_size,
            cfg.wt_chunk_dim,
            cfg.wt_chunk_size,
        )

        for a_c in self._iter_dim(a, cfg.a_chunk_dim, cfg.a_chunk_size):
            for wt_c in self._iter_dim(wt, cfg.wt_chunk_dim, cfg.wt_chunk_size):
                yield a_c, wt_c

    # --- core profiling ---

    def _log_tensor_shape(
        self,
        layer_name: str,
        layer_type: str,
        a: Tensor,
        wt: Tensor,
    ) -> None:
        """Log one GEMM chunk shape for debugging."""
        logger.debug(
            "[shape] %s (%s) | a: %s (%s) | wt: %s (%s) | matrix size: %s",
            layer_name,
            layer_type,
            list(a.shape),
            a.dtype,
            list(wt.shape),
            wt.dtype,
            f"M ({a.shape[-2]}) * N ({wt.shape[-2]}) * K ({a.shape[-1]}) = {a.shape[-2] * wt.shape[-2] * a.shape[-1]}",
        )

    def _profile_cycle(
        self,
        layer_name: str,
        layer_type: str,
        a: Tensor,
        wt: Tensor,
    ) -> None:
        """Run cycle simulation for one GEMM chunk."""
        if self.cycle_fn is None:
            return

        sim_out = self.cycle_fn(a, wt)
        items = sim_out if isinstance(sim_out, list) else [("", sim_out)]

        if layer_name not in self.results:
            self.results[layer_name] = [LayerResult(layer_type, label) for label, _ in items]

        mac_op = a.numel() * wt.shape[-2]

        for r, (_, tensor) in zip(self.results[layer_name], items, strict=True):
            r.mac_op += mac_op
            r.cycle += int(tensor.sum().item())

    def _profile_value(
        self,
        layer_name: str,
        layer_type: str,
        a: Tensor,
        wt: Tensor,
    ) -> None:
        """Run value simulation and accumulate accuracy metrics."""
        if self.error_fn is None:
            return

        sim_out = self.error_fn(a, wt)
        items = sim_out if isinstance(sim_out, list) else [("", sim_out)]

        if layer_name not in self.results:
            self.results[layer_name] = [LayerResult(layer_type, label) for label, _ in items]

        # Result count is the number of output elements
        # Output shape is [..., M, N] where a is [..., M, K] and wt is [..., N, K]
        result_count = a.shape[-2] * wt.shape[-2]
        for dim in a.shape[:-2]:
            result_count *= dim

        for r, (_, ulp) in zip(self.results[layer_name], items, strict=True):
            r.result_count += result_count
            r.mismatch += int((ulp > 0).sum().item())
            r.total_ulp += int(ulp.sum().item())
            r.max_ulp = max(r.max_ulp, int(ulp.max().item()))

    # --- summary ---

    def speedup_summary(self) -> str:
        """Build cycle summary table."""
        if not self.results:
            return "No results available."

        return speedup_summary(self.arch_name, self.results, False)

    def accuracy_summary(self) -> str:
        """Build value-accuracy summary table."""
        if not self.results:
            return "No results available."

        return accuracy_summary(self.arch_name, self.results, False)
