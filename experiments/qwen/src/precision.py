"""Numerical diagnostics, not model-performance experiments."""
from math import gcd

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
    # The quadrature grid itself must retain its requested resolution. Building
    # 65k midpoint coordinates in BF16 collapses many points; FP16 overflows
    # arange near its maximum. Promote low-precision knots for diagnostics.
    work_dtype = torch.float64 if knots.dtype == torch.float64 else torch.float32
    knots_work = knots.to(work_dtype)
    def integrate(n):
        u = (torch.arange(n, device=base.device, dtype=work_dtype) + .5) / n
        delta = quantile(knots_work[:, None, :].expand(-1, n, -1), u.expand(base.numel(), -1))
        actual = bounded_cast(base[:, None], delta, cap).double() - base.double()[:, None]
        return actual.mean(1), actual.ne(0).double().mean(1), actual.abs().amax(1)
    low, _, _ = integrate(grid // 2)
    high, changed, max_delta = integrate(grid)
    ideal = expected(knots_work).double()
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
def rounded_marginal_difference(base, knots_a, knots_b, cap, grid=8192):
    """Compare two sampled marginal quantile curves after the actual dtype/cap map."""
    if (base.ndim!=1 or knots_a.shape!=(base.numel(),9) or knots_b.shape!=knots_a.shape
            or type(grid)is not int or grid<16 or cap<0):
        raise ValueError("expected coordinates, matching nine-knot marginals, nonnegative cap and grid >= 16")
    if (not torch.isfinite(base).all() or not torch.isfinite(knots_a).all()
            or not torch.isfinite(knots_b).all()):
        raise ValueError("rounded marginal inputs must be finite")
    work_dtype=torch.float64 if knots_a.dtype==torch.float64 or knots_b.dtype==torch.float64 else torch.float32
    u=(torch.arange(grid,device=base.device,dtype=work_dtype)+.5)/grid
    ua=u.expand(base.numel(),-1)
    qa=quantile(knots_a.to(work_dtype)[:,None,:].expand(-1,grid,-1),ua)
    qb=quantile(knots_b.to(work_dtype)[:,None,:].expand(-1,grid,-1),ua)
    wa=bounded_cast(base[:,None],qa,cap)
    wb=bounded_cast(base[:,None],qb,cap)
    difference=(wa.float()-wb.float()).abs()
    return {"coordinates":base.numel(),"quantile_grid":grid,
            "changed_fraction":difference.ne(0).float().mean().item(),
            "max_abs_effective_weight_difference":difference.max().item(),
            "note":"midpoint quantile-grid comparison after dtype rounding/cap; not an exact distribution-distance bound"}


def stratified_coordinate_indices(shape, coordinates=128, device="cpu"):
    """Deterministically stratify rows and spread samples across matrix columns."""
    if len(shape)!=2 or min(shape)<1 or coordinates<1:
        raise ValueError("expected positive matrix shape and coordinate count")
    rows,cols=map(int,shape)
    count=min(int(coordinates),rows*cols)
    stride=max(1,round(cols*0.6180339887498948))
    while gcd(stride,cols)!=1:
        stride+=1
    sample=torch.arange(count,device=device,dtype=torch.long)
    # Sample the center of each equal-width row stratum. The previous
    # floor(sample * rows / count) selected only the first `count` rows when
    # count < rows, biasing the Qwen rounding diagnostic toward the top rows.
    row=((2*sample+1)*rows)//(2*count)
    col=sample*stride%cols
    return row*cols+col


@torch.no_grad()
def controller_rounding_audit(controller, base, h, cap, coordinates=128, grid=1024, static=False):
    if base.ndim!=2:
        raise ValueError("controller rounding audit requires a matrix weight")
    indices=stratified_coordinate_indices(base.shape,coordinates,base.device)
    knots = controller.marginal_knots(base, h, cap, indices, static=static)
    report=rounding_audit(base.flatten()[indices], knots, cap, grid)
    report["coordinate_indices_flat"]=indices.tolist()
    report["coordinate_rows_cols"]=[[index//base.shape[1],index%base.shape[1]]
                                    for index in report["coordinate_indices_flat"]]
    report["coordinate_sampling"]="row-stratified; golden-ratio column stride coprime to matrix width"
    return report
