# Copyright (c) 2024 ZHOU XiaoLong and ZHU ZiXuan
# SPDX-License-Identifier: MIT

"""Shared helpers for experiment scripts."""

import argparse
import logging
import os
import sys
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

from datasets import Dataset, load_from_disk

# --- project cache ---


WEIGHTS_DIR = Path(__file__).resolve().parents[1] / "weights"
"""Project weights cache directory."""


# --- cli args ---


def parse_args(description: str) -> argparse.Namespace:
    """Parse shared CLI arguments for profiling scripts."""
    parser = argparse.ArgumentParser(description=description)

    parser.add_argument("--data", type=str, required=True, help="Dataset directory")
    parser.add_argument("--split", type=str, required=True, help="Dataset split")
    parser.add_argument("--arch", type=str, required=True, help="Architecture to simulate")
    parser.add_argument("--cycle", action="store_true", help="Run cycle simulation")
    parser.add_argument("--value", action="store_true", help="Run value simulation")
    parser.add_argument("--compile-only", action="store_true", help="Run compile only")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO"],
        help="Log level for file output (default: INFO)",
    )
    parser.add_argument("--num-threads", type=int, default=None)
    parser.add_argument(
        "--data-type",
        type=str,
        required=True,
        choices=["i16q12", "fp16", "bf16", "fp32"],
        help="Data type for simulation",
    )
    parser.add_argument(
        "--sweep-mode",
        type=str,
        default=None,
        choices=["encode", "window", "product_width", "segment"],
        help="Sweep mode (cycle: encode/window, value: product_width/segment)",
    )

    args = parser.parse_args()

    # --- validate args ---

    if args.sweep_mode is not None:
        if args.arch != "cigma":
            parser.error(f"--sweep-mode requires --arch cigma, got {args.arch}")
        if args.cycle and args.sweep_mode not in ("encode", "window"):
            parser.error(f"Invalid cycle sweep mode: {args.sweep_mode}")
        if args.value and args.sweep_mode not in ("product_width", "segment"):
            parser.error(f"Invalid value sweep mode: {args.sweep_mode}")

    return args


# --- dataset ---


def load_dataset(data_dir: str, split: str) -> Dataset:
    """Load a local HuggingFace dataset split."""
    path = Path(data_dir)
    if not path.is_dir():
        msg = f"Dataset directory not found: {data_dir}"
        raise FileNotFoundError(msg)
    full_ds = load_from_disk(str(path))
    ds = full_ds[split]
    return ds


# --- logging ---


def make_log_name(model_name: str, sims: list[str], arch: str, datatype: str, sweep_mode: str | None) -> str:
    """Build experiment log filename stem."""
    log_name = f"{model_name}_{'_'.join(sims)}_{arch}_{datatype}"
    if sweep_mode is not None:
        log_name += f"_{sweep_mode}"
    return log_name


def setup_experiment_logger(
    log_file: Path,
    file_log_level: Literal["DEBUG", "INFO"] = "INFO",
) -> None:
    """Configure root logger with console and file handlers."""
    log_level = getattr(logging, file_log_level)

    fmt = "%(asctime)s | %(name)s | %(levelname)s | %(message)s"
    formatter = logging.Formatter(fmt, datefmt="%Y-%m-%d %H:%M:%S")

    # --- root ---

    root = logging.getLogger()
    root.handlers.clear()
    root_level = min(logging.INFO, log_level) if log_file else logging.INFO
    root.setLevel(root_level)

    # --- console ---

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    root.addHandler(console_handler)

    # --- file ---

    log_file.parent.mkdir(parents=True, exist_ok=True)

    file_handler = logging.FileHandler(log_file, "w", encoding="utf-8")
    file_handler.setLevel(log_level)
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)


@contextmanager
def redirect_stderr_to_file(log_file: str) -> Generator[None, None, None]:
    """Temporarily redirect stderr to a file."""
    log_fd = os.open(log_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    sys_stderr_fd = os.dup(sys.stderr.fileno())
    try:
        sys.stderr.flush()
        os.dup2(log_fd, sys.stderr.fileno())
        yield
    finally:
        sys.stderr.flush()
        os.dup2(sys_stderr_fd, sys.stderr.fileno())
        os.close(sys_stderr_fd)
        os.close(log_fd)
