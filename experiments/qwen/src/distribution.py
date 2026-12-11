"""Bounded, prompt-conditioned distributions over actual weight coordinates."""
import math
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def knots_from_logits(logits, cap):
    """Ten positive spacings: two margins and eight intervals."""
    return (2 * logits.softmax(dim=-1).cumsum(dim=-1)[..., :9] - 1) * cap


def quantile(knots, u):
    v = u.clamp(0, 1) * 8
    k = v.floor().long().clamp(0, 7)
    left = knots.gather(-1, k.unsqueeze(-1)).squeeze(-1)
    right = knots.gather(-1, (k + 1).unsqueeze(-1)).squeeze(-1)
    return left + (v - k) * (right - left)


def expected(knots):
    return (knots[..., 0] + 2 * knots[..., 1:8].sum(-1) + knots[..., 8]) / 16


def _linear_quantiles(values, probabilities):
    """Exact linear-interpolation quantiles without torch.quantile's size limit."""
    flat=values.reshape(-1)
    if flat.numel()==0:
        raise ValueError("quantiles require at least one value")
    n=flat.numel()
    result=[]
    for probability in probabilities:
        position=(n-1)*probability
        lower=math.floor(position)
        upper=math.ceil(position)
        low=torch.kthvalue(flat,lower+1).values
        if upper==lower:
            result.append(low)
        else:
            high=torch.kthvalue(flat,upper+1).values
            result.append(low+(high-low)*(position-lower))
    return torch.stack(result)


def copula_uniform(e, b, g):
    if b.shape[-1]:
        e = (e + (b * g).sum(-1)) / (1 + b.square().sum(-1)).sqrt()
    return (0.5 * (1 + torch.erf(e / math.sqrt(2)))).clamp(0, 1)


def bounded_cast(base, delta, cap, *, reference=None):
    """Conservative rounding: if dtype rounding crosses the cap, retain W0."""
    if cap == 0:
        return base
    compute_dtype = torch.float64 if base.dtype == torch.float64 else torch.float32
    if reference is None:
        reference = base.to(compute_dtype)
    elif (reference.shape!=base.shape or reference.device!=base.device
          or reference.dtype!=compute_dtype):
        raise ValueError("cached cast reference shape, device, or dtype mismatch")
    value = (reference + delta.to(compute_dtype)).to(base.dtype)
    return torch.where((value.to(compute_dtype) - reference).abs() <= cap, value, base)


def stats(base, eff, cap):
    with torch.no_grad():
        z = (eff.float() - base.float()).flatten()
        rms = base.float().square().mean().sqrt().item()
        return {"cap_abs": float(cap), "base_rms": rms,
                "delta_rms": z.square().mean().sqrt().item(),
                "delta_max": z.abs().max().item(),
                "changed_fraction": z.ne(0).float().mean().item(),
                "abs_q50_q90_q99": _linear_quantiles(z.abs(),(.5,.9,.99)).tolist()}


class Controller(nn.Module):
    def __init__(self, rows, cols, hidden, d=4, chunk=65536, initial_support_fraction=.25):
        super().__init__()
        self.rows, self.cols, self.d, self.chunk = rows, cols, d, chunk
        self.prompt = nn.Linear(hidden, 16)
        self.row = nn.Embedding(rows, 4)
        self.col = nn.Embedding(cols, 4)
        self.net = nn.Sequential(nn.Linear(25, 16), nn.Tanh(), nn.Linear(16, 10 + d))
        self._base_flat_cache = None
        self._base_flat_cache_key = None
        self._base_flat_cache_norm = None
        if not 0 < initial_support_fraction < 1:
            raise ValueError("initial support fraction must be in (0,1)")
        # Ignoring the small random feature contribution, support is ±fraction*cap.
        # The two margin logits and eight unit interval spacings sum to 8/fraction.
        margin = math.log(4 * (1 - initial_support_fraction) / initial_support_fraction)
        with torch.no_grad():
            self.net[-1].bias[:10].zero_()
            self.net[-1].bias[0] = self.net[-1].bias[9] = margin
            self.net[-1].weight.mul_(.1)

    def _base_flat_and_norm(self, base):
        """Reuse FP32 base coordinates while the frozen parameter storage is unchanged."""
        key=(base.data_ptr(),base._version,base.device,base.dtype,tuple(base.shape))
        if self._base_flat_cache_key!=key:
            flat=base.detach().float().flatten()
            norm=flat.square().mean().sqrt().clamp_min(1e-12)
            self._base_flat_cache=flat
            self._base_flat_cache_norm=norm
            self._base_flat_cache_key=key
        return self._base_flat_cache,self._base_flat_cache_norm

    def _cached_base_reference(self,base):
        if base.dtype==torch.float64 or self._base_flat_cache is None:
            return None
        key=(base.data_ptr(),base._version,base.device,base.dtype,tuple(base.shape))
        if self._base_flat_cache_key!=key:
            return None
        return self._base_flat_cache.view_as(base)

    def _parameters_for(self, h, ix, w, cap):
        features = torch.cat((h.expand(ix.numel(), -1), self.row(ix // self.cols),
                              self.col(ix % self.cols), w[:, None]), -1)
        out = self.net(features)
        return knots_from_logits(out[:, :10], cap), out[:, 10:]

    def _part(self, h, ix, w, e, g, cap, mode):
        q, b = self._parameters_for(h, ix, w, cap)
        if mode == "mean":
            return expected(q)
        if mode == "ind":
            b = torch.zeros_like(b)
        return quantile(q, copula_uniform(e, b, g))

    @torch.no_grad()
    def marginal_knots(self, base, h, cap, indices, static=False):
        """Inspect selected coordinates only; no random draw or full weight materialization."""
        if tuple(base.shape) != (self.rows, self.cols):
            raise ValueError("weight shape mismatch")
        flat,norm=self._base_flat_and_norm(base)
        h = self.prompt(torch.zeros_like(h) if static else h.float())
        q, _ = self._parameters_for(h, indices, flat[indices] / norm, cap)
        return q

    def delta(self, base, h, cap, rng, mode="corr", static=False, recompute=True):
        if mode not in {"corr", "ind", "mean"}:
            raise ValueError(mode)
        if tuple(base.shape) != (self.rows, self.cols) or cap < 0:
            raise ValueError("weight shape or cap")
        if h.ndim != 1 or h.numel() != self.prompt.in_features:
            raise ValueError("controller requires a single prompt embedding")
        if cap == 0:
            return torch.zeros_like(base, dtype=torch.float32)
        h = self.prompt(torch.zeros_like(h) if static else h.float())
        flat,norm=self._base_flat_and_norm(base)
        # Draw all noise before chunking: changing chunk does not change RNG mapping.
        if mode == "mean":
            e, g = torch.zeros_like(flat), flat.new_zeros(self.d)
        else:
            e = torch.randn(flat.shape, device=flat.device, generator=rng)
            g = torch.randn(self.d, device=flat.device, generator=rng)
        parts = []
        index_dtype = torch.int32 if flat.numel()-1 <= torch.iinfo(torch.int32).max else torch.long
        for start in range(0, flat.numel(), self.chunk):
            end = min(start + self.chunk, flat.numel())
            # Embedding accepts int32 indices; checkpointed chunks retain these
            # coordinate inputs for backward, so avoid doubling their storage.
            ix = torch.arange(start, end, device=flat.device, dtype=index_dtype)
            args = (h, ix, flat[start:end] / norm, e[start:end], g)
            def fn(hh, ii, ww, ee, gg):
                return self._part(hh, ii, ww, ee, gg, cap, mode)
            parts.append(checkpoint(fn, *args, use_reentrant=False)
                         if recompute and torch.is_grad_enabled() else fn(*args))
        return torch.cat(parts).reshape_as(base)

    def effective(self, base, h, cap, rng, mode="corr", static=False, recompute=True):
        delta=self.delta(base,h,cap,rng,mode,static,recompute)
        return bounded_cast(base,delta,cap,reference=self._cached_base_reference(base))


class LowRank(nn.Module):
    """Ordinary unbounded LoRA-style additive reference, not the main mechanism."""
    def __init__(self, rows, cols, rank=8):
        super().__init__()
        self.a = nn.Parameter(torch.empty(rank, cols))
        self.b = nn.Parameter(torch.zeros(rows, rank))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def effective(self, base):
        return (base.float() + self.b @ self.a).to(base.dtype)


class BoundLinear(nn.Module):
    """Actual dense W_eff is bound once across the whole forward/generate call."""
    def __init__(self, base):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError("expected nn.Linear")
        self.base = base
        # Keep request-local autograd tensors outside nn.Module's parameter and
        # buffer registries. Some model/runtime combinations may reserve names
        # on the wrapped module; a plain dict avoids PyTorch __setattr__ treating
        # an effective weight as a replacement Parameter.
        self._binding_state = {"effective": None}
        self.bind_count = 0

    @property
    def _effective(self):
        return self._binding_state["effective"]

    @contextmanager
    def bind(self, weight):
        if self._effective is not None:
            raise RuntimeError("nested/concurrent binding is not supported")
        if weight.shape != self.base.weight.shape or weight.dtype != self.base.weight.dtype:
            raise ValueError("effective weight shape or dtype")
        self._binding_state["effective"] = weight
        self.bind_count += 1
        try:
            yield
        finally:
            self._binding_state["effective"] = None

    def forward(self, x):
        weight = self._binding_state["effective"]
        if weight is None:
            return self.base(x)
        return F.linear(x, weight, self.base.bias)
