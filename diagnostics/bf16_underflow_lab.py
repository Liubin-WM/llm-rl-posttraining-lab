"""Measure BF16 update absorption at a fixed learning rate on CPU."""
import argparse
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class Trace:
    direct_changed: list[float]
    master_changed: list[float]
    master_bf16_view_changed: list[float]
    direct_rms: list[float]
    master_rms: list[float]


def experiment(steps: int = 64, lr: float = 1e-6, seed: int = 7) -> Trace:
    if steps < 1 or not 0 < lr < 0.01:
        raise ValueError("Use positive steps and a learning rate between zero and 0.01")
    rng = torch.Generator().manual_seed(seed)
    start = 0.5 + torch.rand(1, 10_000, generator=rng)
    start[:, :100] = 1e-4
    direct = torch.nn.Parameter(start.bfloat16())
    initial_bf16 = direct.detach().clone()
    master = torch.nn.Parameter(initial_bf16.float())
    initial_fp32 = master.detach().clone()
    # Linear reduction yields equally sized gradients in both precision modes.
    inputs = torch.ones_like(start)
    opt_direct = torch.optim.SGD([direct], lr=lr)
    opt_master = torch.optim.SGD([master], lr=lr)
    trace = Trace([], [], [], [], [])
    for _ in range(steps):
        opt_direct.zero_grad(set_to_none=True)
        F.linear(inputs.bfloat16(), direct).float().sum().backward()
        opt_direct.step()
        opt_master.zero_grad(set_to_none=True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            output = F.linear(inputs, master)
        output.float().sum().backward()
        opt_master.step()
        with torch.no_grad():
            trace.direct_changed.append((direct != initial_bf16).float().mean().item())
            trace.master_changed.append((master != initial_fp32).float().mean().item())
            trace.master_bf16_view_changed.append((master.bfloat16() != initial_bf16).float().mean().item())
            trace.direct_rms.append((direct.float() - initial_fp32).square().mean().sqrt().item())
            trace.master_rms.append((master - initial_fp32).square().mean().sqrt().item())
    return trace


def plot(trace: Trace, output: Path) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(8, 5), layout="constrained", facecolor="#f7fafc")
    FigureCanvasAgg(figure)
    changed, movement = figure.subplots(2, sharex=True)
    steps = range(1, len(trace.direct_changed) + 1)
    for values, label, color, style in (
        (trace.direct_changed, "BF16 parameters", "#c34730", "-"),
        (trace.master_changed, "FP32 master", "#14569b", "-"),
        (trace.master_bf16_view_changed, "FP32 master rounded to BF16", "#267a54", "--"),
    ):
        changed.plot(steps, [100 * v for v in values], label=label, color=color, linestyle=style)
    changed.set(title="Where a small SGD update goes", ylabel="Weights changed (%)", ylim=(-5, 105))
    changed.legend(loc="center right", frameon=False)
    movement.plot(steps, trace.direct_rms, color="#c34730", label="BF16 parameters")
    movement.plot(steps, trace.master_rms, color="#14569b", label="FP32 master")
    movement.set(xlabel="Optimizer step", ylabel="RMS weight movement")
    for axis in (changed, movement):
        axis.grid(alpha=0.20)
        axis.spines[["top", "right"]].set_visible(False)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160, metadata={"Software": None})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--output", type=Path, default=Path("assets/bf16_updates.png"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    trace = experiment(steps=args.steps)
    print(f"First-step frozen weights: BF16 {100*(1-trace.direct_changed[0]):.2f}%, "
          f"FP32 master {100*(1-trace.master_changed[0]):.2f}%")
    plot(trace, args.output)


if __name__ == "__main__":
    main()
