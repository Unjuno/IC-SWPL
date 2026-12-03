"""IC-SWPL v2: bounded quantile weight distributions, NumPy float64.

Only initialization draws hidden randomness. Forward and loss_grad receive all
normal random variables explicitly. One row/draw uses one vector of actual
weights; the fixed output bias is never perturbed. Quantile endpoints are
learnable interior points, not forcibly pinned to the cap boundaries.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.special import ndtr, softmax


@dataclass(frozen=True)
class BaseSpec:
    d: int = 8
    m: int = 64

    def __post_init__(self):
        if self.d < 1 or self.m < 1:
            raise ValueError('Positive input dimension and hidden width required')

    @property
    def P(self):
        return self.m * (self.d + 2) + 1

    @property
    def J(self):
        return self.P - 1

    @property
    def hidden_count(self):
        return self.m * (self.d + 1)


def _inputs(spec, x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != spec.d:
        raise ValueError(f'Expected x[N,{spec.d}]')
    return x


def base_init(spec: BaseSpec, seed=0):
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    theta = np.zeros(spec.P, dtype=np.float64)
    theta[:spec.m*spec.d] = rng.normal(0., np.sqrt(2./(spec.d+spec.m)), spec.m*spec.d)
    theta[spec.hidden_count:spec.J] = rng.normal(0., np.sqrt(2./(spec.m+1)), spec.m)
    return theta


def base_forward(spec: BaseSpec, theta, x):
    x = _inputs(spec, x)
    theta = np.asarray(theta, dtype=np.float64)
    if theta.shape != (spec.P,):
        raise ValueError('Base weight shape mismatch')
    W = theta[:spec.m*spec.d].reshape(spec.m, spec.d)
    hidden = np.tanh(x @ W.T + theta[spec.m*spec.d:spec.hidden_count])
    return hidden @ theta[spec.hidden_count:spec.J] + theta[-1]


def base_loss_grad(spec: BaseSpec, theta, x, y):
    x = _inputs(spec, x)
    y = np.asarray(y, dtype=np.float64)
    if y.shape != (len(x),):
        raise ValueError('Expected y[N]')
    theta = np.asarray(theta, dtype=np.float64)
    W = theta[:spec.m*spec.d].reshape(spec.m, spec.d)
    v = theta[spec.hidden_count:spec.J]
    hidden = np.tanh(x @ W.T + theta[spec.m*spec.d:spec.hidden_count])
    prediction = hidden @ v + theta[-1]
    error = prediction-y
    dy = 2.*error/len(x)
    dh = dy[:, None]*v*(1.-hidden*hidden)
    grad = np.empty(spec.P, dtype=np.float64)
    grad[:spec.m*spec.d] = (dh.T@x).ravel()
    grad[spec.m*spec.d:spec.hidden_count] = dh.sum(axis=0)
    grad[spec.hidden_count:spec.J] = hidden.T@dy
    grad[-1] = dy.sum()
    return float(np.mean(error*error)), grad


def effective_forward(spec: BaseSpec, theta, x, return_hidden=False):
    x = _inputs(spec, x)
    theta = np.asarray(theta, dtype=np.float64)
    if theta.ndim != 3 or theta.shape[0] != len(x) or theta.shape[2] != spec.P:
        raise ValueError('Expected effective weights [N,R,P]')
    W = theta[..., :spec.m*spec.d].reshape(*theta.shape[:2], spec.m, spec.d)
    hidden = np.tanh(np.einsum('nrmd,nd->nrm', W, x, optimize=False)
                     + theta[..., spec.m*spec.d:spec.hidden_count])
    pred = np.sum(hidden*theta[..., spec.hidden_count:spec.J], axis=-1)+theta[..., -1]
    return (pred, hidden) if return_hidden else pred


def effective_backward(spec: BaseSpec, theta, x, hidden, dy):
    dh = dy[..., None]*theta[..., spec.hidden_count:spec.J]*(1.-hidden*hidden)
    result = np.empty(theta.shape, dtype=np.float64)
    result[..., :spec.m*spec.d] = (dh[..., None]*x[:, None, None, :]).reshape(*dy.shape, spec.m*spec.d)
    result[..., spec.m*spec.d:spec.hidden_count] = dh
    result[..., spec.hidden_count:spec.J] = dy[..., None]*hidden
    result[..., -1] = dy
    return result


class QuantileWeightModel:
    """Shared per-weight generator and optional normalized Gaussian factors.

    asymmetric: learn a piecewise-linear quantile with K intervals.
    symmetric: project those knots around their learned endpoint midpoint.
    deterministic: one bounded point head, with no unused distribution heads.
    """

    def __init__(self, spec: BaseSpec, theta0, family='asymmetric', rank=4,
                 conditioned=True, kappa=.05, hgen=4, bins=8,
                 init_scale=.2, factor_init_sd=.1):
        if family not in ('asymmetric', 'symmetric', 'deterministic'):
            raise ValueError('Unknown quantile family')
        if rank < 0 or hgen < 1 or bins < 1 or kappa < 0:
            raise ValueError('Invalid dimensions or cap')
        if not (0 < init_scale < 1) or factor_init_sd < 0:
            raise ValueError('Invalid initialization scale')
        if family == 'deterministic' and rank != 0:
            raise ValueError('Deterministic model must have rank=0')
        self.spec = spec
        self.family, self.rank = family, int(rank)
        self.conditioned = bool(conditioned)
        self.kappa, self.hgen, self.bins = float(kappa), int(hgen), int(bins)
        self.init_scale, self.factor_init_sd = float(init_scale), float(factor_init_sd)
        self.theta0 = np.array(theta0, dtype=np.float64, copy=True)
        if self.theta0.shape != (spec.P,):
            raise ValueError('Wrong fixed base shape')
        self.theta0.setflags(write=False)
        self.layer_rms = np.array([np.sqrt(np.mean(self.theta0[:spec.hidden_count]**2)),
                                   np.sqrt(np.mean(self.theta0[spec.hidden_count:]**2))])
        scales = np.maximum(self.layer_rms, 1.e-3)
        self.coordinate_scale = np.concatenate([np.full(spec.hidden_count, scales[0]),
                                                np.full(spec.m, scales[1])])
        self.caps = self.kappa*self.coordinate_scale
        self.caps.setflags(write=False)
        self.coordinate_scale.setflags(write=False)
        rows = np.linspace(-1., 1., spec.m) if spec.m > 1 else np.zeros(1)
        cols = np.linspace(-1., 1., spec.d) if spec.d > 1 else np.zeros(1)
        self.static_features = np.zeros((spec.J, 6), dtype=np.float64)
        self.static_features[:, 0] = self.theta0[:-1]/self.coordinate_scale
        self.static_features[:spec.m*spec.d, 1] = np.repeat(rows, spec.d)
        self.static_features[:spec.m*spec.d, 2] = np.tile(cols, spec.m)
        self.static_features[spec.m*spec.d:, 1] = np.tile(rows, 2)
        self.static_features[:spec.m*spec.d, 3] = 1.
        self.static_features[spec.m*spec.d:spec.hidden_count, 4] = 1.
        self.static_features[spec.hidden_count:, 5] = 1.
        self.static_features.setflags(write=False)
        self.outdim = 1 if family == 'deterministic' else bins+2+rank
        self.layout: dict[str, dict[str, Any]] = {}
        self.n_params = 0
        if conditioned:
            self._add('wc', (spec.d, hgen))
        self._add('wm', (6, hgen))
        self._add('bh', (hgen,))
        self._add('wo', (hgen, self.outdim))
        self._add('bo', (self.outdim,))

    def _add(self, key, shape):
        count = int(np.prod(shape))
        self.layout[key] = dict(start=self.n_params, stop=self.n_params+count, shape=list(shape))
        self.n_params += count

    def views(self, phi):
        phi = np.asarray(phi, dtype=np.float64)
        if phi.shape != (self.n_params,):
            raise ValueError('Generator parameter shape mismatch')
        return {key: phi[v['start']:v['stop']].reshape(v['shape']) for key, v in self.layout.items()}

    def init(self, seed=0):
        rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
        phi = np.zeros(self.n_params, dtype=np.float64)
        v = self.views(phi)
        sd = np.sqrt(2./(6+(self.spec.d if self.conditioned else 0)+self.hgen))
        if self.conditioned:
            v['wc'][:] = rng.normal(0., sd, v['wc'].shape)
        v['wm'][:] = rng.normal(0., sd, v['wm'].shape)
        if self.family != 'deterministic':
            probs = np.r_[(1.-self.init_scale)/2.,
                          np.full(self.bins, self.init_scale/self.bins),
                          (1.-self.init_scale)/2.]
            v['bo'][:self.bins+2] = np.log(probs)
            if self.rank:
                v['wo'][:, self.bins+2:] = rng.normal(0., self.factor_init_sd,
                                                     (self.hgen, self.rank))
        return phi

    def metadata(self):
        return dict(d=self.spec.d, m=self.spec.m, P=self.spec.P, J=self.spec.J,
                    family=self.family, rank=self.rank, conditioned=self.conditioned,
                    kappa=self.kappa, hgen=self.hgen, bins=self.bins,
                    init_scale=self.init_scale, factor_init_sd=self.factor_init_sd,
                    n_params=self.n_params, stored_parameters=self.spec.P+self.n_params,
                    cached_derived_feature_values=int(self.static_features.size),
                    cached_derived_cap_values=int(self.caps.size),
                    fixed_output_bias=True, layout=self.layout,
                    layer_rms=self.layer_rms.tolist(),
                    feature_definition=['theta0/layer_RMS_floor1e-3',
                        'hidden_neuron_position_-1_to_1', 'input_position_-1_to_1_or_zero',
                        'is_input_weight', 'is_hidden_bias', 'is_readout_weight'],
                    storage_note='Parameter count excludes recomputable metadata/caps and runtime activations; these caches consume memory.')

    def _distribution(self, phi, context):
        context = _inputs(self.spec, context)
        v = self.views(phi)
        pre = np.broadcast_to(self.static_features@v['wm']+v['bh'],
                              (len(context), self.spec.J, self.hgen)).copy()
        if self.conditioned:
            pre += (context@v['wc'])[:, None, :]
        feat = np.tanh(pre)
        raw = feat@v['wo']+v['bo']
        if self.family == 'deterministic':
            mean = self.caps*np.tanh(raw[..., 0])
            return dict(mean=mean, knots=None, raw_knots=None, prob=None,
                        b=np.empty((len(context), self.spec.J, 0)),
                        raw=raw, feat=feat, context=context)
        prob = softmax(raw[..., :self.bins+2], axis=-1)
        raw_knots = self.caps[None, :, None]*(-1.+2.*np.cumsum(prob, axis=-1)[..., :self.bins+1])
        if self.family == 'symmetric':
            center = .5*(raw_knots[..., :1]+raw_knots[..., -1:])
            knots = center+.5*(raw_knots-raw_knots[..., ::-1])
        else:
            knots = raw_knots
        mean = (knots[..., 0]+knots[..., -1]+2.*np.sum(knots[..., 1:-1], axis=-1))/(2.*self.bins)
        return dict(mean=mean, knots=knots, raw_knots=raw_knots, prob=prob,
                    b=raw[..., self.bins+2:], raw=raw, feat=feat, context=context)

    def distribution(self, phi, context):
        d = self._distribution(phi, context)
        return {key: d[key] for key in ('knots', 'raw_knots', 'mean', 'b')} | {'caps':self.caps}

    def _forward(self, phi, x, eps=None, g=None, context=None,
                 mean_only=False, independent=False):
        x = _inputs(self.spec, x)
        context = x if context is None else _inputs(self.spec, context)
        if len(context) != len(x):
            raise ValueError('Context and input batch mismatch')
        dist = self._distribution(phi, context)
        deterministic = mean_only or self.family == 'deterministic'
        z = uniforms = index = frac = den = None
        if deterministic:
            delta = dist['mean'][:, None, :]
        else:
            eps = np.asarray(eps, dtype=np.float64)
            if eps.ndim != 3 or eps.shape[0] != len(x) or eps.shape[2] != self.spec.J:
                raise ValueError('Explicit eps[N,R,J] required')
            if self.rank and not independent:
                g = np.asarray(g, dtype=np.float64)
                if g.shape != (*eps.shape[:2], self.rank):
                    raise ValueError('Explicit shared g[N,R,rank] required')
                den = np.sqrt(1.+np.sum(dist['b']**2, axis=-1))
                z = (eps+np.einsum('njk,nrk->nrj', dist['b'], g, optimize=False))/den[:, None, :]
            else:
                z = eps
            uniforms = ndtr(z)
            ku = self.bins*uniforms
            index = np.minimum(np.floor(ku).astype(np.int64), self.bins-1)
            frac = ku-index
            # Axes after gathering: [input, weight, draw] -> [input, draw, weight].
            lo = np.take_along_axis(dist['knots'], index.transpose(0, 2, 1), axis=2).transpose(0, 2, 1)
            hi = np.take_along_axis(dist['knots'], (index+1).transpose(0, 2, 1), axis=2).transpose(0, 2, 1)
            delta = (1.-frac)*lo+frac*hi
        theta = np.empty((*delta.shape[:2], self.spec.P), dtype=np.float64)
        theta[..., :-1] = self.theta0[:-1]+delta
        theta[..., -1] = self.theta0[-1]
        pred, hidden = effective_forward(self.spec, theta, x, return_hidden=True)
        return pred, dict(dist=dist, x=x, eps=eps, g=g, delta=delta,
                          effective_theta=theta, hidden=hidden, z=z, uniforms=uniforms,
                          index=index, frac=frac, den=den, deterministic=deterministic,
                          independent=independent)

    def forward(self, phi, x, eps=None, g=None, context=None, mean_only=False,
                independent=False, return_aux=False):
        pred, aux = self._forward(phi, x, eps, g, context, mean_only, independent)
        if not return_aux:
            return pred
        dist = aux.pop('dist')
        aux.update({key:dist[key] for key in ('knots','raw_knots','mean','b')})
        aux['caps'] = self.caps
        return pred, aux

    def loss_grad(self, phi, x, y, eps=None, g=None, context=None,
                  mean_only=False, independent=False):
        x = _inputs(self.spec, x)
        y = np.asarray(y, dtype=np.float64)
        if y.shape != (len(x),):
            raise ValueError('Expected y[N]')
        pred, aux = self._forward(phi, x, eps, g, context, mean_only, independent)
        error = pred-y[:, None]
        dy = 2.*error/error.size
        gd = effective_backward(self.spec, aux['effective_theta'], x, aux['hidden'], dy)[..., :-1]
        dist = aux['dist']
        graw = np.zeros_like(dist['raw'])
        if self.family == 'deterministic':
            graw[..., 0] = gd[:, 0, :]*self.caps*(1.-np.tanh(dist['raw'][..., 0])**2)
        else:
            if aux['deterministic']:
                weights = np.full(self.bins+1, 1./self.bins)
                weights[[0, -1]] *= .5
                gknots = gd[:, 0, :, None]*weights
            else:
                index, frac = aux['index'], aux['frac']
                offsets = (np.arange(len(x)*self.spec.J).reshape(len(x), 1, self.spec.J)
                           *(self.bins+1))
                count = len(x)*self.spec.J*(self.bins+1)
                lower = np.bincount((offsets+index).ravel(), weights=(gd*(1.-frac)).ravel(), minlength=count)
                upper = np.bincount((offsets+index+1).ravel(), weights=(gd*frac).ravel(), minlength=count)
                gknots = (lower+upper).reshape(len(x), self.spec.J, self.bins+1)
                if self.rank and not independent:
                    lo = np.take_along_axis(dist['knots'], index.transpose(0, 2, 1), axis=2).transpose(0, 2, 1)
                    hi = np.take_along_axis(dist['knots'], (index+1).transpose(0, 2, 1), axis=2).transpose(0, 2, 1)
                    gz = gd*self.bins*(hi-lo)*np.exp(-.5*aux['z']**2)/np.sqrt(2.*np.pi)
                    # dz/db = g/den - z*b/den^2. The shared normal is per input/draw.
                    gb = np.einsum('nrj,nrk->njk', gz, aux['g'], optimize=False)/aux['den'][..., None]
                    gb -= (np.sum(gz*aux['z'], axis=1)/aux['den']**2)[..., None]*dist['b']
                    graw[..., self.bins+2:] = gb
            if self.family == 'symmetric':
                gc = np.sum(gknots, axis=-1)
                gknots = .5*(gknots-gknots[..., ::-1])
                gknots[..., 0] += .5*gc
                gknots[..., -1] += .5*gc
            gp = np.zeros_like(dist['prob'])
            gp[..., :self.bins+1] = 2.*self.caps[None, :, None]*np.cumsum(gknots[..., ::-1], axis=-1)[..., ::-1]
            probs = dist['prob']
            graw[..., :self.bins+2] = probs*(gp-np.sum(gp*probs, axis=-1, keepdims=True))
        grad = np.zeros(self.n_params, dtype=np.float64)
        gv, pv = self.views(grad), self.views(phi)
        feat = dist['feat']
        gv['wo'][:] = feat.reshape(-1, self.hgen).T@graw.reshape(-1, self.outdim)
        gv['bo'][:] = np.sum(graw, axis=(0, 1))
        gpre = (graw@pv['wo'].T)*(1.-feat*feat)
        if self.conditioned:
            gv['wc'][:] = dist['context'].T@np.sum(gpre, axis=1)
        gv['wm'][:] = self.static_features.T@np.sum(gpre, axis=0)
        gv['bh'][:] = np.sum(gpre, axis=(0, 1))
        return float(np.mean(error*error)), grad


__all__ = ['BaseSpec','base_init','base_forward','base_loss_grad',
           'effective_forward','effective_backward','QuantileWeightModel']
