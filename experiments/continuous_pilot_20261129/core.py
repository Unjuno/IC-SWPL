"""IC-SWPL v1 numerical core (NumPy/SciPy, float64).

No optimizer, dataset, or random stream is hidden in forward/loss_grad.
Base flat order: W[m,d], hidden_bias[m], readout[m], output_bias[1].
Random inputs are explicit arrays eps[B,R,P]. The objective is the mean of
the B*R squared losses, never the loss of an ensemble mean prediction.

Parameter layout entries are JSON-compatible {start, stop, shape} records.
`views(phi)` exposes reshape views of a flat vector for independent auditing.
`forward(..., return_aux=True)` returns (prediction, auxiliary_dictionary).
Predictions always have shape [B,R]; deterministic/mean-only calls use R=1.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.special import expit, softmax


@dataclass(frozen=True)
class BaseSpec:
    d: int = 2
    m: int = 16

    def __post_init__(self):
        if self.d < 1 or self.m < 1:
            raise ValueError("d and m must be positive")

    @property
    def P(self) -> int:
        return self.m * (self.d + 2) + 1

    @property
    def hidden_count(self) -> int:
        return self.m * (self.d + 1)

    @property
    def layout(self) -> dict[str, dict[str, Any]]:
        d, m = self.d, self.m
        return {
            "W": {"start": 0, "stop": m*d, "shape": [m, d]},
            "hidden_bias": {"start": m*d, "stop": m*(d+1), "shape": [m]},
            "readout": {"start": m*(d+1), "stop": m*(d+2), "shape": [m]},
            "output_bias": {"start": m*(d+2), "stop": self.P, "shape": [1]},
        }


def base_views(spec: BaseSpec, theta: np.ndarray) -> dict[str, np.ndarray]:
    theta = np.asarray(theta, dtype=np.float64)
    if theta.shape != (spec.P,):
        raise ValueError(f"theta must have shape {(spec.P,)}")
    return {k: theta[v["start"]:v["stop"]].reshape(v["shape"])
            for k, v in spec.layout.items()}


def base_init(spec: BaseSpec, seed=0) -> np.ndarray:
    """Glorot-style normal hidden/readout initialization; zero biases."""
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    theta = np.zeros(spec.P, dtype=np.float64)
    p = base_views(spec, theta)
    p["W"][:] = rng.normal(0.0, np.sqrt(2.0/(spec.d+spec.m)), p["W"].shape)
    p["readout"][:] = rng.normal(0.0, np.sqrt(2.0/(spec.m+1)), spec.m)
    return theta


def _x(spec: BaseSpec, x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != spec.d:
        raise ValueError(f"x must have shape [B,{spec.d}]")
    return x


def base_forward(spec: BaseSpec, theta: np.ndarray, x: np.ndarray) -> np.ndarray:
    x = _x(spec, x)
    p = base_views(spec, theta)
    hidden = np.tanh(x @ p["W"].T + p["hidden_bias"])
    return hidden @ p["readout"] + p["output_bias"][0]


def base_loss_grad(spec: BaseSpec, theta: np.ndarray, x: np.ndarray,
                   y: np.ndarray) -> tuple[float, np.ndarray]:
    x = _x(spec, x)
    y = np.asarray(y, dtype=np.float64)
    if y.shape != (len(x),):
        raise ValueError("y must have shape [B]")
    p = base_views(spec, theta)
    hidden = np.tanh(x @ p["W"].T + p["hidden_bias"])
    prediction = hidden @ p["readout"] + p["output_bias"][0]
    error = prediction-y
    dy = (2.0/len(x))*error
    dh = dy[:, None]*p["readout"][None, :]*(1.0-hidden*hidden)
    grad = np.zeros(spec.P, dtype=np.float64)
    g = base_views(spec, grad)
    g["W"][:] = dh.T @ x
    g["hidden_bias"][:] = dh.sum(axis=0)
    g["readout"][:] = hidden.T @ dy
    g["output_bias"][0] = dy.sum()
    return float(np.mean(error*error)), grad


def effective_forward(spec: BaseSpec, theta: np.ndarray, x: np.ndarray,
                      return_hidden: bool = False):
    """Direct forward for sample-specific theta[B,R,P]."""
    x = _x(spec, x)
    theta = np.asarray(theta, dtype=np.float64)
    if theta.ndim != 3 or theta.shape[0] != len(x) or theta.shape[2] != spec.P:
        raise ValueError("effective theta must have shape [B,R,P]")
    B, R, _ = theta.shape
    m, d = spec.m, spec.d
    W = theta[..., :m*d].reshape(B, R, m, d)
    hb = theta[..., m*d:m*(d+1)]
    v = theta[..., m*(d+1):m*(d+2)]
    b = theta[..., -1]
    hidden = np.tanh(np.einsum("brmd,bd->brm", W, x, optimize=False)+hb)
    pred = np.sum(hidden*v, axis=-1)+b
    if return_hidden:
        return pred, hidden
    return pred


def effective_backward(spec: BaseSpec, theta: np.ndarray, x: np.ndarray,
                       hidden: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """Backprop supplied output derivative into all effective weights."""
    B, R, _ = theta.shape
    m, d = spec.m, spec.d
    v = theta[..., m*(d+1):m*(d+2)]
    dh = dy[..., None]*v*(1.0-hidden*hidden)
    grad = np.empty((B, R, spec.P), dtype=np.float64)
    grad[..., :m*d] = (dh[..., None]*x[:, None, None, :]).reshape(B, R, m*d)
    grad[..., m*d:m*(d+1)] = dh
    grad[..., m*(d+1):m*(d+2)] = dy[..., None]*hidden
    grad[..., -1] = dy
    return grad


class PerturbationModel:
    """Bounded conditional stochastic weight perturbations.

    Modes S (free mean), S0 (exact zero mean), I (S without off-diagonal
    dependence), U (input-independent S), D (deterministic conditional
    correction), C (ordinary full-weight continuation), B (frozen base).
    `theta0` is copied and marked read-only. C's trainable phi is its own
    weight vector; it never mutates theta0.
    """

    stochastic_modes = frozenset(("S", "S0", "U", "I"))

    def __init__(self, spec: BaseSpec, theta0: np.ndarray, mode: str = "S",
                 kappa: float = 0.1, init_scale: float = 0.2,
                 hgen: int = 16, hdet: int = 156):
        if mode not in ("S", "S0", "I", "U", "D", "C", "B"):
            raise ValueError(f"Unsupported mode {mode}")
        if kappa < 0 or not (0 < init_scale < 1):
            raise ValueError("kappa>=0 and 0<init_scale<1 required")
        self.spec, self.mode = spec, mode
        self.kappa, self.init_scale = float(kappa), float(init_scale)
        self.hgen, self.hdet = int(hgen), int(hdet)
        self.theta0 = np.array(theta0, dtype=np.float64, copy=True)
        if self.theta0.shape != (spec.P,):
            raise ValueError("wrong base weight shape")
        self.theta0.setflags(write=False)
        hidden_rms = np.sqrt(np.mean(self.theta0[:spec.hidden_count]**2))
        output_rms = np.sqrt(np.mean(self.theta0[spec.hidden_count:]**2))
        self.layer_rms = np.array([hidden_rms, output_rms], dtype=np.float64)
        self.caps = np.concatenate((
            np.full(spec.hidden_count, kappa*max(hidden_rms, 1e-3)),
            np.full(spec.P-spec.hidden_count, kappa*max(output_rms, 1e-3)),
        )).astype(np.float64)
        self.caps.setflags(write=False)
        self.lower_rows, self.lower_cols = np.tril_indices(spec.P, k=-1)
        self.Q = len(self.lower_rows)
        self.layout: dict[str, dict[str, Any]] = {}
        self.n_params = 0
        self.nheads = 2 if mode == "S0" else (1 if mode == "D" else 4)
        if mode in ("S", "S0", "I", "D"):
            h = hdet if mode == "D" else hgen
            out = spec.P*self.nheads
            for name, shape in (("w1", (spec.d, h)), ("b1", (h,)),
                                ("w2", (h, out)), ("b2", (out,))):
                self._add(name, shape)
        elif mode == "U":
            self._add("raw", (spec.P, 4))
        elif mode == "C":
            self._add("theta", (spec.P,))
        if mode in ("S", "S0"):
            self._add("L", (spec.d+1, self.Q))
        elif mode == "U":
            self._add("L", (1, self.Q))

    def _add(self, name: str, shape: tuple[int, ...]):
        n = int(np.prod(shape))
        self.layout[name] = {"start": self.n_params, "stop": self.n_params+n,
                             "shape": list(shape)}
        self.n_params += n

    def views(self, phi: np.ndarray) -> dict[str, np.ndarray]:
        phi = np.asarray(phi, dtype=np.float64)
        if phi.shape != (self.n_params,):
            raise ValueError(f"phi must have shape {(self.n_params,)}")
        return {k: phi[v["start"]:v["stop"]].reshape(v["shape"])
                for k, v in self.layout.items()}

    def metadata(self) -> dict[str, Any]:
        return {"d": self.spec.d, "m": self.spec.m, "P": self.spec.P,
                "mode": self.mode, "kappa": self.kappa,
                "init_scale": self.init_scale, "hgen": self.hgen,
                "hdet": self.hdet, "n_params": self.n_params,
                "layout": self.layout, "base_layout": self.spec.layout,
                "layer_rms": self.layer_rms.tolist()}

    def init(self, seed=0) -> np.ndarray:
        rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
        phi = np.zeros(self.n_params, dtype=np.float64)
        p = self.views(phi)
        if self.mode == "C":
            p["theta"][:] = self.theta0
            return phi
        if self.mode == "B":
            return phi
        if "w1" in p:
            p["w1"][:] = rng.normal(0.0, np.sqrt(2.0/(self.spec.d+p["w1"].shape[1])),
                                      p["w1"].shape)
        if self.mode == "D":
            return phi
        raw = p["raw"] if self.mode == "U" else p["b2"].reshape(self.spec.P, self.nheads)
        if self.mode == "S0":
            raw[:, 0] = np.log(self.init_scale)-np.log1p(-self.init_scale)
            raw[:, 1] = np.log(np.expm1(1.0))
        else:
            raw[:, 0] = np.log((1.0-self.init_scale)/2.0)
            raw[:, 1] = np.log((1.0-self.init_scale)/2.0)
            raw[:, 2] = np.log(self.init_scale)
            raw[:, 3] = np.log(np.expm1(1.0))
        return phi

    def _distribution(self, phi: np.ndarray, context: np.ndarray,
                      need_A: bool = True) -> dict[str, Any]:
        context = _x(self.spec, context)
        p = self.views(phi)
        B, P = len(context), self.spec.P
        feat = None
        if self.mode in ("B", "C"):
            mu = np.zeros((B, P), dtype=np.float64)
            if self.mode == "C":
                mu[:] = p["theta"]-self.theta0
            return {"mu": mu, "s": np.zeros_like(mu), "a": np.zeros_like(mu),
                    "A": None, "raw": None, "feat": None, "prob": None,
                    "aug": None, "context": context}
        if self.mode == "U":
            raw = np.broadcast_to(p["raw"], (B, P, 4))
            aug = np.ones((B, 1), dtype=np.float64)
        else:
            feat = np.tanh(context @ p["w1"]+p["b1"])
            raw = (feat @ p["w2"]+p["b2"]).reshape(B, P, self.nheads)
            aug = np.concatenate((np.ones((B, 1)), context), axis=1)
        if self.mode == "D":
            return {"mu": self.caps*np.tanh(raw[..., 0]),
                    "s": np.zeros((B, P)), "a": np.zeros((B, P)),
                    "A": None, "raw": raw, "feat": feat, "prob": None,
                    "aug": aug, "context": context}
        if self.mode == "S0":
            prob = expit(raw[..., 0])
            mu = np.zeros((B, P), dtype=np.float64)
            s = self.caps*prob
            a = np.logaddexp(0.0, raw[..., 1])
        else:
            prob = softmax(raw[..., :3], axis=-1)
            mu = self.caps*(prob[..., 0]-prob[..., 1])
            s = self.caps*prob[..., 2]
            a = np.logaddexp(0.0, raw[..., 3])
        A = None
        if need_A:
            A = np.zeros((B, P, P), dtype=np.float64)
            if "L" in p:
                A[:, self.lower_rows, self.lower_cols] = aug @ p["L"]
            diag = np.arange(P)
            A[:, diag, diag] = a
        return {"mu": mu, "s": s, "a": a, "A": A, "raw": raw,
                "feat": feat, "prob": prob, "aug": aug, "context": context}

    def distribution(self, phi: np.ndarray, context: np.ndarray) -> dict[str, np.ndarray | None]:
        """Conditional moments/transform parameters, without drawing noise.

        `s` is the amplitude bound, NOT the standard deviation. A=None for
        deterministic modes. A is the pre-tanh noise transformation matrix.
        """
        dist = self._distribution(phi, context)
        return {name: dist[name] for name in ("mu", "s", "a", "A")}

    def _forward(self, phi: np.ndarray, x: np.ndarray, eps: np.ndarray | None,
                 context: np.ndarray | None = None, mean_only: bool = False,
                 independent: bool = False, need_hidden: bool = False):
        x = _x(self.spec, x)
        context = x if context is None else _x(self.spec, context)
        if len(context) != len(x):
            raise ValueError("context and input batch sizes differ")
        dist = self._distribution(phi, context, need_A=not mean_only)
        mu, s = dist["mu"], dist["s"]
        noise = None
        if self.mode not in self.stochastic_modes or mean_only:
            delta = mu[:, None, :]
        else:
            if eps is None:
                raise ValueError("Explicit eps[B,R,P] required for stochastic forward")
            eps = np.asarray(eps, dtype=np.float64)
            if eps.ndim != 3 or eps.shape[0] != len(x) or eps.shape[2] != self.spec.P:
                raise ValueError("eps must have shape [B,R,P]")
            if independent:
                row_sd = np.sqrt(np.sum(dist["A"]*dist["A"], axis=-1))
                pre_noise = row_sd[:, None, :]*eps
            else:
                pre_noise = np.matmul(eps, dist["A"].transpose(0, 2, 1))
            noise = np.tanh(pre_noise)
            delta = mu[:, None, :]+s[:, None, :]*noise
        theta = self.theta0[None, None, :]+delta
        prediction, hidden = effective_forward(self.spec, theta, x, return_hidden=True)
        return prediction, {"dist": dist, "delta": delta, "effective_theta": theta,
                            "noise": noise, "hidden": hidden if need_hidden else None,
                            "eps": eps, "x": x, "mean_only": mean_only,
                            "independent": independent}

    def forward(self, phi: np.ndarray, x: np.ndarray, eps: np.ndarray | None = None,
                context: np.ndarray | None = None, mean_only: bool = False,
                independent: bool = False, return_aux: bool = False):
        pred, aux = self._forward(phi, x, eps, context, mean_only, independent)
        if return_aux:
            public = {k: v for k, v in aux.items() if k != "dist"}
            public.update({k: aux["dist"][k] for k in ("mu", "s", "a", "A")})
            public["caps"] = self.caps
            return pred, public
        return pred

    def loss_grad(self, phi: np.ndarray, x: np.ndarray, y: np.ndarray,
                  eps: np.ndarray | None = None,
                  context: np.ndarray | None = None) -> tuple[float, np.ndarray]:
        x = _x(self.spec, x)
        y = np.asarray(y, dtype=np.float64)
        if y.shape != (len(x),):
            raise ValueError("y must have shape [B]")
        if self.mode == "C":
            return base_loss_grad(self.spec, phi, x, y)
        if self.mode == "B":
            pred = base_forward(self.spec, self.theta0, x)
            return float(np.mean((pred-y)**2)), np.empty(0, dtype=np.float64)
        pred, aux = self._forward(phi, x, eps, context, need_hidden=True)
        error = pred-y[:, None]
        dy = 2.0*error/error.size
        gt = effective_backward(self.spec, aux["effective_theta"], x, aux["hidden"], dy)
        dist = aux["dist"]
        gmu = gt.sum(axis=1)
        grad = np.zeros(self.n_params, dtype=np.float64)
        g, p = self.views(grad), self.views(phi)
        raw = dist["raw"]
        graw = np.zeros_like(raw)
        if self.mode == "D":
            graw[..., 0] = gmu*self.caps*(1.0-np.tanh(raw[..., 0])**2)
        else:
            noise = aux["noise"]
            gs = np.sum(gt*noise, axis=1)
            gnoise_pre = gt*dist["s"][:, None, :]*(1.0-noise*noise)
            gA = np.matmul(gnoise_pre.transpose(0, 2, 1), eps)
            ga = np.diagonal(gA, axis1=1, axis2=2)
            if "L" in g:
                g["L"][:] = dist["aug"].T @ gA[:, self.lower_rows, self.lower_cols]
            if self.mode == "S0":
                prob = dist["prob"]
                graw[..., 0] = gs*self.caps*prob*(1.0-prob)
                graw[..., 1] = ga*expit(raw[..., 1])
            else:
                gp = self.caps[None, :, None]*np.stack((gmu, -gmu, gs), axis=-1)
                prob = dist["prob"]
                graw[..., :3] = prob*(gp-np.sum(gp*prob, axis=-1, keepdims=True))
                graw[..., 3] = ga*expit(raw[..., 3])
        if self.mode == "U":
            g["raw"][:] = graw.sum(axis=0)
        else:
            gout = graw.reshape(len(x), -1)
            feat = dist["feat"]
            g["w2"][:] = feat.T @ gout
            g["b2"][:] = gout.sum(axis=0)
            gfeat = (gout @ p["w2"].T)*(1.0-feat*feat)
            g["w1"][:] = dist["context"].T @ gfeat
            g["b1"][:] = gfeat.sum(axis=0)
        return float(np.mean(error*error)), grad


__all__ = ["BaseSpec", "base_views", "base_init", "base_forward",
           "base_loss_grad", "effective_forward", "effective_backward",
           "PerturbationModel"]
