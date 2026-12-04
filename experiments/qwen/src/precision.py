"""Numerical diagnostics, not model-performance experiments."""
import torch
from .distribution import bounded_cast, expected, quantile


@torch.no_grad()
def rounding_audit(base, knots, cap, grid=1024):
    """Deterministic midpoint quadrature of the implemented dtype/cap mapping.

    This estimates E[W_eff] for a sample of coordinates, not an exact rounded mean.
    Compare two nested grid resolutions; no answer or random draw is consumed.
    """
    if base.ndim != 1 or knots.shape != (base.numel(), 9) or grid < 16 or grid % 2:
        raise ValueError("expected coordinate vector, nine knots, even grid >= 16")
    def integrate(n):
        u = (torch.arange(n, device=base.device, dtype=knots.dtype) + .5) / n
        delta = quantile(knots[:, None, :].expand(-1, n, -1), u.expand(base.numel(), -1))
        actual = bounded_cast(base[:, None], delta, cap).double() - base.double()[:, None]
        return actual.mean(1), actual.ne(0).double().mean(1), actual.abs().amax(1)
    low, _, _ = integrate(grid // 2)
    high, changed, max_delta = integrate(grid)
    ideal = expected(knots).double()
    mean_path = bounded_cast(base, ideal, cap).double() - base.double()
    def rms(z):
        return z.square().mean().sqrt().item()
    return {"coordinates": base.numel(), "quadrature_grid": grid,
            "quadrature_refinement_rms": rms(high - low),
            "rounded_mean_vs_ideal_rms": rms(high - ideal),
            "rounded_mean_vs_mean_path_rms": rms(high - mean_path),
            "rounded_mean_vs_mean_path_max": (high - mean_path).abs().max().item(),
            "mean_changed_probability": changed.mean().item(),
            "mean_changed_probability_by_coordinate": changed.tolist(),
            "rounded_mean_minus_ideal_by_coordinate": (high - ideal).tolist(),
            "rounded_mean_minus_mean_path_by_coordinate": (high - mean_path).tolist(),
            "max_realized_delta": max_delta.max().item(), "cap_abs": float(cap),
            "coordinate_base_values": base.tolist(),
            "note": "midpoint quadrature on selected coordinates; not a model-wide certified bound"}


@torch.no_grad()
def controller_rounding_audit(controller, base, h, cap, coordinates=128, grid=1024, static=False):
    n = min(coordinates, base.numel())
    if n < 1:
        raise ValueError("no coordinates")
    indices = torch.arange(n, device=base.device, dtype=torch.long) * base.numel() // n
    knots = controller.marginal_knots(base, h, cap, indices, static=static)
    return rounding_audit(base.flatten()[indices], knots, cap, grid)
