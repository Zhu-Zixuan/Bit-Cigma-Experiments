from collections import OrderedDict
from dataclasses import dataclass

import torch
from torch import Tensor, nn


def calc_sqnr(ref: Tensor, sim: Tensor) -> float:
    signal_power = torch.sum(ref**2)
    noise_power = torch.sum((ref - sim) ** 2)

    if noise_power == 0:
        return float("inf")

    sqnr = 10 * torch.log10(signal_power / noise_power)
    return sqnr.item()


def calc_rmse(ref: Tensor, sim: Tensor) -> float:
    mse = nn.functional.mse_loss(sim, ref)
    rmse = torch.sqrt(mse)
    return rmse.item()


def calc_ae(ref: Tensor, sim: Tensor) -> tuple[float, float]:
    ae = torch.abs(ref - sim)
    return ae.max().item(), ae.mean().item()


def calc_ulp(ref_bin: Tensor, sim_bin: Tensor, bits: int) -> Tensor:
    sign_mask = 1 << (bits - 1)
    ref_is_neg = (ref_bin & sign_mask) != 0
    sim_is_neg = (sim_bin & sign_mask) != 0

    ref_mapped = torch.where(ref_is_neg, sign_mask - ref_bin, ref_bin)
    sim_mapped = torch.where(sim_is_neg, sign_mask - sim_bin, sim_bin)

    ulp = (ref_mapped - sim_mapped).abs()
    return ulp


@dataclass
class LayerResult:
    """Accumulated profiling statistics for one layer (or one sweep point)."""

    # name: str
    type: str
    label: str

    mac_op: int = 0
    cycle: int = 0

    result_count: int = 0
    mismatch: int = 0
    total_ulp: int = 0
    max_ulp: int = 0


def speedup_summary(title: str, all_results: OrderedDict[str, list[LayerResult]], show_layer_details: bool) -> str:
    """Build cycle summary table."""
    lines: list[str] = []

    # --- Part 1: Per-layer breakdown ---

    if show_layer_details:
        header = f"{'Layer':<50} | {'Type':<15} | {'Label':<20} | {'MACs':>20} | {'Cycles':>20} | {'Speedup':>10}"
        lines.append(header)
        lines.append("-" * len(header))

    # Collect totals per label
    totals: dict[str, tuple[int, int]] = {}  # label -> (macs, cycles)

    for layer_name, results in all_results.items():
        for r in results:
            if show_layer_details:
                speedup = r.mac_op / r.cycle if r.cycle > 0 else float("inf")
                line = f"{layer_name:<50} | {r.type:<15} | {r.label:<20} | {r.mac_op:>20,} | {r.cycle:>20,} | {speedup:>10.4f}"
                lines.append(line)

            if r.label not in totals:
                totals[r.label] = (0, 0)
            macs, cycles = totals[r.label]
            totals[r.label] = (macs + r.mac_op, cycles + r.cycle)

    if show_layer_details:
        lines.append("")

    # --- Part 2: Aggregate summary ---

    agg_header = f"{'Label':<20} | {'MACs':>15} | {'Cycles':>15} | {'Speedup':>10}"
    lines.append("=" * len(agg_header))
    lines.append(f"{title} CYCLE SUMMARY")
    lines.append("=" * len(agg_header))
    lines.append(agg_header)
    lines.append("-" * len(agg_header))

    for label, (macs, cycles) in totals.items():
        speedup = macs / cycles if cycles > 0 else float("inf")
        line = f"{label:<20} | {macs:>15,} | {cycles:>15,} | {speedup:>10.4f}"
        lines.append(line)

    lines.append("=" * len(agg_header))
    lines.append("")
    return "\n".join(lines)


def accuracy_summary(title: str, all_results: OrderedDict[str, list[LayerResult]], show_layer_details: bool) -> str:
    """Build value-accuracy summary table."""
    lines: list[str] = []

    # --- Part 1: Per-layer breakdown ---

    if show_layer_details:
        header = f"{'Layer':<50} | {'Type':<15} | {'Label':<20} | {'Results':>15} | {'Mismatches':>15} | {'Proportion':>10} | {'Mean ULP':>12} | {'Max ULP':>10}"
        lines.append(header)
        lines.append("-" * len(header))

    # Collect totals per label
    totals: dict[str, tuple[int, int, int, int]] = {}  # label -> (count, mismatch, ulp, max_ulp)

    for layer_name, results in all_results.items():
        for r in results:
            if show_layer_details:
                mean_ulp = r.total_ulp / max(r.mismatch, 1)
                proportion = r.mismatch / max(r.result_count, 1)
                line = f"{layer_name:<50} | {r.type:<15} | {r.label:<20} | {r.result_count:>15,} | {r.mismatch:>15,} | {proportion:>10.4e} | {mean_ulp:>12.8f} | {r.max_ulp:>10,}"
                lines.append(line)

            # Accumulate totals
            if r.label not in totals:
                totals[r.label] = (0, 0, 0, 0)
            count, mismatch, ulp, max_ulp = totals[r.label]
            totals[r.label] = (
                count + r.result_count,
                mismatch + r.mismatch,
                ulp + r.total_ulp,
                max(max_ulp, r.max_ulp),
            )

    if show_layer_details:
        lines.append("")

    # --- Part 2: Aggregate summary ---

    agg_header = f"{'Label':<20} | {'Results':>15} | {'Mismatches':>15} | {'Proportion':>10} | {'Mean ULP':>12} | {'Max ULP':>10}"
    lines.append("=" * len(agg_header))
    lines.append(f"{title} ACCURACY SUMMARY")
    lines.append("=" * len(agg_header))
    lines.append(agg_header)
    lines.append("-" * len(agg_header))

    for label, (count, mismatch, ulp, max_ulp) in totals.items():
        mean_ulp = ulp / max(mismatch, 1)
        proportion = mismatch / max(count, 1)
        line = (
            f"{label:<20} | {count:>15,} | {mismatch:>15,} | {proportion:>10.4e} | {mean_ulp:>12.8f} | {max_ulp:>10,}"
        )
        lines.append(line)

    lines.append("=" * len(agg_header))
    lines.append("")
    return "\n".join(lines)
