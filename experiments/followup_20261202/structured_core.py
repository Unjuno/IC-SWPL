"""Structured dependence controls for the IC-SWPL follow-up.

The original numerical core is imported unchanged.  The new structures only
replace its learned strictly lower triangular dependency coefficients:
  independent: A(x) = diag(a(x))
  rank_update: A(x) = diag(a(x)) + F(x) @ basis_Q.T
Here F(x) is affine in the input and basis_Q has fixed orthonormal columns.
The UPDATE has rank at most rank; A and the post-tanh covariance need not.
All modes use the original P-dimensional explicit normal input epsilon.
"""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any
import numpy as np
from scipy.special import expit

LEGACY_ROOT = Path(__file__).resolve().parent.parent / "icswpl_pilot_v1"
if str(LEGACY_ROOT) not in sys.path:
    sys.path.insert(0, str(LEGACY_ROOT))
from core import BaseSpec, PerturbationModel, effective_backward, _x


class StructuredPerturbationModel(PerturbationModel):
    """Original heads, with an independently specified dependency structure."""

    def __init__(self, spec: BaseSpec, theta0: np.ndarray, mode: str = "S0",
                 structure: str = "full", rank: int = 0,
                 basis_seed: Any = None, basis_Q: np.ndarray | None = None,
                 caps_override: np.ndarray | None = None,
                 kappa: float = .5, init_scale: float = .2,
                 hgen: int = 16, hdet: int = 156):
        if structure not in ("full", "independent", "rank_update"):
            raise ValueError("structure must be full, independent, or rank_update")
        if structure != "full" and mode not in ("S0", "S"):
            raise ValueError("structured controls are defined only for S0/S")
        super().__init__(spec, theta0, mode, kappa, init_scale, hgen, hdet)
        self.structure = structure
        self.rank = int(rank)
        self.basis_seed = basis_seed
        if structure != "full":
            entry = self.layout.pop("L")
            if entry["stop"] != self.n_params:
                raise AssertionError("Original dependency coefficients are not last")
            self.n_params = entry["start"]
        if structure == "rank_update":
            if not 1 <= self.rank <= spec.P:
                raise ValueError("rank must be between 1 and P")
            if basis_Q is None:
                if basis_seed is None:
                    raise ValueError("An explicit basis seed or basis_Q is required")
                normal = np.random.default_rng(basis_seed).normal(size=(spec.P, self.rank))
                q, r = np.linalg.qr(normal, mode="reduced")
                signs = np.where(np.diag(r) >= 0., 1., -1.)
                basis_Q = q * signs
            self.basis_Q = np.array(basis_Q, dtype=np.float64, copy=True)
            if self.basis_Q.shape != (spec.P, self.rank):
                raise ValueError("basis_Q has wrong shape")
            if not np.allclose(self.basis_Q.T @ self.basis_Q, np.eye(self.rank),
                               rtol=0., atol=1e-12):
                raise ValueError("basis_Q columns must be orthonormal")
            self._add("F", (spec.d + 1, spec.P, self.rank))
        else:
            if self.rank != 0:
                raise ValueError("rank must be zero for full/independent")
            self.basis_Q = np.empty((spec.P, 0), dtype=np.float64)
        self.basis_Q.setflags(write=False)
        if caps_override is not None:
            caps = np.array(caps_override, dtype=np.float64, copy=True)
            if caps.shape != (spec.P,) or not np.isfinite(caps).all() or (caps < 0.).any():
                raise ValueError("caps_override must be a finite nonnegative P-vector")
            caps.setflags(write=False)
            self.caps = caps

    def metadata(self) -> dict[str, Any]:
        result = super().metadata()
        fixed = int(self.basis_Q.size)
        stored = self.n_params if self.mode == "C" else self.spec.P + self.n_params + fixed
        if self.mode == "B":
            stored = self.spec.P
        result.update(structure=self.structure, rank=self.rank,
                      basis_seed=self.basis_seed, fixed_parameters=fixed,
                      stored_parameters=stored,
                      rank_scope="additive pre-tanh linear update only")
        return result

    def _distribution(self, phi, context, need_A=True):
        result = super()._distribution(phi, context, need_A)
        if self.structure == "rank_update" and need_A:
            factors = np.einsum("bi,ijk->bjk", result["aug"], self.views(phi)["F"],
                                optimize=False)
            result["A"] += factors @ self.basis_Q.T
        return result

    def loss_grad(self, phi, x, y, eps=None, context=None):
        if self.structure == "full":
            return super().loss_grad(phi, x, y, eps, context)
        x = _x(self.spec, x)
        y = np.asarray(y, dtype=np.float64)
        if y.shape != (len(x),):
            raise ValueError("y must have shape [B]")
        pred, aux = self._forward(phi, x, eps, context, need_hidden=True)
        error = pred - y[:, None]
        dy = (2. / error.size) * error
        gt = effective_backward(self.spec, aux["effective_theta"], x,
                                aux["hidden"], dy)
        dist = aux["dist"]
        gmu = gt.sum(axis=1)
        grad = np.zeros(self.n_params, dtype=np.float64)
        g, p = self.views(grad), self.views(phi)
        raw = dist["raw"]
        graw = np.zeros_like(raw)
        gs = np.sum(gt * aux["noise"], axis=1)
        gpre = gt * dist["s"][:, None, :] * (1. - aux["noise"] ** 2)
        gA = np.matmul(gpre.transpose(0, 2, 1), np.asarray(eps, dtype=np.float64))
        ga = np.diagonal(gA, axis1=1, axis2=2)
        if self.structure == "rank_update":
            g["F"][:] = np.einsum("bi,bjk->ijk", dist["aug"], gA @ self.basis_Q,
                                   optimize=False)
        if self.mode == "S0":
            probability = dist["prob"]
            graw[..., 0] = gs * self.caps * probability * (1. - probability)
            graw[..., 1] = ga * expit(raw[..., 1])
        else:
            gp = self.caps[None, :, None] * np.stack((gmu, -gmu, gs), axis=-1)
            probability = dist["prob"]
            graw[..., :3] = probability * (gp - np.sum(gp * probability,
                                                       axis=-1, keepdims=True))
            graw[..., 3] = ga * expit(raw[..., 3])
        gout = graw.reshape(len(x), -1)
        g["w2"][:] = dist["feat"].T @ gout
        g["b2"][:] = gout.sum(axis=0)
        gfeat = (gout @ p["w2"].T) * (1. - dist["feat"] ** 2)
        g["w1"][:] = dist["context"].T @ gfeat
        g["b1"][:] = gfeat.sum(axis=0)
        return float(np.mean(error ** 2)), grad


__all__ = ["BaseSpec", "StructuredPerturbationModel"]
