"""Train a two-dimensional velocity field on a synthetic two-mode distribution."""
import argparse

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class VelocityField(nn.Module):
    def __init__(self, width: int = 64) -> None:
        super().__init__()
        self.network = nn.Sequential(nn.Linear(3, width), nn.SiLU(),
                                     nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 2))

    def forward(self, points: Tensor, times: Tensor) -> Tensor:
        return self.network(torch.cat((points, times), dim=-1))


def training_batch(size: int, generator: torch.Generator) -> tuple[Tensor, Tensor, Tensor]:
    source = torch.randn(size, 2, generator=generator)
    modes = torch.randint(0, 2, (size,), generator=generator) * 2 - 1
    centers = torch.stack((modes * 2.0, modes * 0.8), dim=-1)
    target = centers + 0.3 * torch.randn(size, 2, generator=generator)
    times = torch.rand(size, 1, generator=generator)
    mixed = torch.lerp(source, target, times)
    return mixed, times, target - source


@torch.no_grad()
def sample(model: nn.Module, points: Tensor, steps: int = 32) -> Tensor:
    if steps < 1 or points.ndim != 2 or points.shape[-1] != 2:
        raise ValueError("Expected two-dimensional points and positive steps")
    for step in range(steps):
        times = points.new_full((len(points), 1), step / steps)
        points = points + model(points, times) / steps
    return points


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=300)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(42)
    generator = torch.Generator().manual_seed(42)
    model = VelocityField()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    for _ in range(args.iterations):
        points, times, target = training_batch(128, generator)
        loss = F.mse_loss(model(points, times), target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    generated = sample(model, torch.randn(1024, 2, generator=generator))
    print(f"Final batch velocity MSE {loss.item():.4f}")
    print(f"Generated mean {generated.mean(0).tolist()}, std {generated.std(0).tolist()}")


if __name__ == "__main__":
    main()
