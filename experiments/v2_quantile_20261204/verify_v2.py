#!/usr/bin/env python3
"""Independent mathematical/forward/gradient checks for IC-SWPL v2.

The reference forward below does not call the production forward, distribution,
or views methods. Float64 comparisons use explicit inputs and random variates.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
from scipy.special import erf

ROOT = Path(__file__).resolve().parent
CHECKS = ROOT / 'checks'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ComparisonLog:
    def __init__(self):
        self.records = []

    def compare(self, name, observed, expected, atol=2.e-11, rtol=2.e-10):
        a, b = np.asarray(observed), np.asarray(expected)
        if a.shape != b.shape:
            raise AssertionError(f'{name}: shape {a.shape} != {b.shape}')
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise AssertionError(name + ': nonfinite result')
        error = np.abs(a-b)
        allowed = atol + rtol*np.abs(b)
        passed = bool(np.all(error <= allowed))
        scaled = np.divide(error, allowed, out=np.zeros_like(error, dtype=float),
                           where=allowed > 0.)
        scaled = np.where((allowed == 0.) & (error > 0.), np.inf, scaled)
        row = dict(name=name, count=int(a.size), passed=passed,
                   maximum_absolute_difference=float(error.max(initial=0.)),
                   maximum_scaled_difference=float(scaled.max(initial=0.)),
                   absolute_tolerance=atol, relative_tolerance=rtol)
        self.records.append(row)
        if not passed:
            raise AssertionError(json.dumps(row))
        return row


def reference_base(theta, x, d, m):
    theta, x = np.asarray(theta), np.asarray(x)
    W = theta[:m*d].reshape(m,d)
    bias = theta[m*d:m*(d+1)]
    readout = theta[m*(d+1):m*(d+2)]
    return np.tanh(x@W.T+bias)@readout+theta[-1]


def reference_metadata(theta, d, m, cap):
    """Construct the six declared static features without production helpers."""
    active = m*(d+2)
    hidden = m*(d+1)
    hidden_rms = np.sqrt(np.mean(theta[:hidden]**2))
    output_rms = np.sqrt(np.mean(theta[hidden:]**2))
    scales = np.r_[np.full(hidden,max(hidden_rms,1.e-3)),
                   np.full(m,max(output_rms,1.e-3))]
    features = np.zeros((active,6))
    features[:,0] = theta[:-1]/scales
    rows = np.linspace(-1.,1.,m) if m > 1 else np.zeros(1)
    columns = np.linspace(-1.,1.,d) if d > 1 else np.zeros(1)
    for j in range(active):
        if j < m*d:
            row,column = divmod(j,d)
            features[j,1:3] = rows[row],columns[column]
            features[j,3] = 1.
        elif j < hidden:
            features[j,1] = rows[j-m*d]
            features[j,4] = 1.
        else:
            features[j,1] = rows[j-hidden]
            features[j,5] = 1.
    return features,cap*scales,np.array([hidden_rms,output_rms])


def reference_parameters(phi, d, h, rank, conditioned, family):
    shapes = []
    if conditioned:
        shapes.append(('wc',(d,h)))
    shapes += [('wm',(6,h)),('bh',(h,))]
    output = 1 if family == 'deterministic' else 10+rank
    shapes += [('wo',(h,output)),('bo',(output,))]
    offset = 0
    params = {}
    for name,shape in shapes:
        count = math.prod(shape)
        params[name] = phi[offset:offset+count].reshape(shape)
        offset += count
    assert offset == len(phi), (offset,len(phi))
    return params


def reference_quantile(knots, uniforms):
    """Independently interpolate fixed-u, eight-interval quantile functions."""
    N,R,P = uniforms.shape
    result = np.empty_like(uniforms)
    for i in range(N):
        for j in range(P):
            result[i,:,j] = np.interp(uniforms[i,:,j],np.linspace(0.,1.,9),knots[i,j])
    return result


def reference_forward(model, phi, x, eps=None, g=None, context=None,
                      mean_only=False, independent=False):
    """Direct computation of the declared model, including unchanged bias."""
    d,m = model.spec.d,model.spec.m
    family,rank,h = model.family,model.rank,model.hgen
    conditioned = model.conditioned
    x = np.asarray(x,dtype=np.float64)
    context = x if context is None else np.asarray(context,dtype=np.float64)
    metadata,caps,layer_rms = reference_metadata(model.theta0,d,m,model.kappa)
    p = reference_parameters(np.asarray(phi),d,h,rank,conditioned,family)
    pre = metadata@p['wm']+p['bh']
    pre = np.broadcast_to(pre,(len(x),)+pre.shape).copy()
    if conditioned:
        pre += (context@p['wc'])[:,None,:]
    hidden = np.tanh(pre)
    raw = hidden@p['wo']+p['bo']
    aux = dict(caps=caps,static_features=metadata,layer_rms=layer_rms)
    if family == 'deterministic':
        mean = caps*np.tanh(raw[...,0])
        delta = mean[:,None,:]
    else:
        logits = raw[...,:10]
        ex = np.exp(logits-logits.max(axis=-1,keepdims=True))
        probabilities = ex/ex.sum(axis=-1,keepdims=True)
        raw_knots = -caps[None,:,None]+2*caps[None,:,None]*np.cumsum(probabilities,axis=-1)[...,:9]
        knots = raw_knots.copy()
        if family == 'symmetric':
            center = (raw_knots[...,0]+raw_knots[...,-1])/2
            knots = center[...,None]+(raw_knots-raw_knots[...,::-1])/2
        mean = (knots[...,0]/2+knots[...,1:-1].sum(axis=-1)+knots[...,-1]/2)/8
        b = raw[...,10:]
        if mean_only:
            delta = mean[:,None,:]
        else:
            if eps is None:
                raise ValueError('Explicit epsilon required')
            z = np.asarray(eps,dtype=np.float64).copy()
            if rank and not independent:
                z += np.einsum('npj,nrj->nrp',b,g)
                z /= np.sqrt(1+(b*b).sum(axis=-1))[:,None,:]
            uniforms = .5*(1+erf(z/np.sqrt(2.)))
            delta = reference_quantile(knots,uniforms)
            aux.update(z=z,uniforms=uniforms)
        aux.update(knots=knots,raw_knots=raw_knots,b=b,probabilities=probabilities)
    theta = np.broadcast_to(model.theta0,(len(x),delta.shape[1],len(model.theta0))).copy()
    theta[...,:-1] += delta
    predictions = np.empty(theta.shape[:2])
    for i in range(len(x)):
        for r in range(theta.shape[1]):
            predictions[i,r] = reference_base(theta[i,r],x[i:i+1],d,m)[0]
    aux.update(mean=mean,delta=delta,effective_theta=theta)
    return predictions,aux


def central_gradient(fn, phi, step=1.e-6):
    phi = np.asarray(phi,dtype=np.float64)
    result = np.empty_like(phi)
    for j in range(len(phi)):
        h = step*max(1.,abs(phi[j]))
        plus,minus = phi.copy(),phi.copy()
        plus[j] += h;minus[j] -= h
        result[j] = (fn(plus)-fn(minus))/(2*h)
    return result


def core_acceptance():
    import core_v2 as production
    from scipy.stats import kstest
    started = time.perf_counter()
    checks = ComparisonLog()
    rng = np.random.default_rng(2026120407)
    spec = production.BaseSpec(2,2)
    theta = production.base_init(spec,91)
    theta[-1] = .271
    x = rng.normal(size=(5,2))
    y = rng.normal(size=5)
    checks.compare('base_forward_independent',production.base_forward(spec,theta,x),
                   reference_base(theta,x,2,2))
    loss,grad = production.base_loss_grad(spec,theta,x,y)
    numerical = central_gradient(lambda p:np.mean((reference_base(p,x,2,2)-y)**2),theta)
    checks.compare('base_all_coefficients_gradient',grad,numerical,atol=1.e-8,rtol=2.e-5)
    checks.compare('base_loss',loss,np.mean((reference_base(theta,x,2,2)-y)**2))
    eps = rng.normal(size=(len(x),4,spec.J))
    gs = rng.normal(size=(len(x),4,2))
    variations = [('asymmetric',2,True),('symmetric',2,True),
                  ('asymmetric',0,True),('symmetric',0,True),
                  ('asymmetric',2,False),('deterministic',0,True)]
    gradient_coefficients = 0
    separate_gradient_coefficients = 0
    invariants = []
    for family,rank,conditioned in variations:
        name = f'{family}_r{rank}_conditional{conditioned}'
        model = production.QuantileWeightModel(spec,theta,family=family,rank=rank,
                    conditioned=conditioned,kappa=.2,hgen=3)
        frozen_before = model.theta0.tobytes()
        phi0 = model.init(73)
        phi = phi0+rng.normal(0.,.18,size=model.n_params)
        factor = gs[:,:,:rank]
        ref,aux = reference_forward(model,phi,x,eps,factor)
        actual,public = model.forward(phi,x,eps,factor,return_aux=True)
        checks.compare(name+'_predictions',actual,ref)
        for key in ['mean','delta','effective_theta','caps']:
            checks.compare(name+'_'+key,public[key],aux[key])
        expected_features,expected_caps,expected_rms = reference_metadata(theta,2,2,.2)
        checks.compare(name+'_metadata',model.static_features,expected_features)
        checks.compare(name+'_caps',model.caps,expected_caps)
        checks.compare(name+'_layer_rms',model.layer_rms,expected_rms)
        if family != 'deterministic':
            for key in ['knots','raw_knots','b','uniforms','z']:
                checks.compare(name+'_'+key,public[key],aux[key])
            assert np.min(np.diff(public['knots'],axis=-1)) >= -1.e-14
            assert np.max(np.abs(public['knots'])-model.caps[None,:,None]) < 1.e-14
            mids = np.broadcast_to(((np.arange(8)+.5)/8)[None,:,None],(len(x),8,spec.J))
            checks.compare(name+'_mean_exact_piecewise_integral',
                reference_quantile(aux['knots'],mids).mean(axis=1),aux['mean'])
            if family == 'symmetric':
                centers = (aux['raw_knots'][...,0]+aux['raw_knots'][...,-1])/2
                checks.compare(name+'_symmetric_mean_free_center',aux['mean'],centers)
                checks.compare(name+'_symmetry',aux['knots']+aux['knots'][...,::-1],
                               np.broadcast_to(2*centers[...,None],aux['knots'].shape))
                assert np.max(np.abs(centers)) > 1.e-5
            if rank:
                initial_distribution = model.distribution(phi0,x)
                assert np.linalg.norm(initial_distribution['b']) > 0
            if not conditioned:
                checks.compare(name+'_input_independence',aux['knots'],
                    np.broadcast_to(aux['knots'][:1],aux['knots'].shape))
        assert np.max(np.abs(public['delta'])-model.caps[None,None,:]) < 1.e-14
        checks.compare(name+'_output_bias_not_perturbed',public['effective_theta'][...,-1],
                       np.full(actual.shape,theta[-1]),atol=0.,rtol=0.)
        value,analytic = model.loss_grad(phi,x,y,eps,factor)
        numerical = central_gradient(lambda p:np.mean((reference_forward(model,p,x,eps,factor)[0]-y[:,None])**2),phi)
        checks.compare(name+'_all_coefficients_gradient',analytic,numerical,
                       atol=1.e-8,rtol=3.e-5)
        checks.compare(name+'_loss',value,np.mean((ref-y[:,None])**2))
        gradient_coefficients += len(phi)
        for mode,extra in [('mean_only',dict(mean_only=True)),
                           ('independent',dict(independent=True))]:
            if family == 'deterministic':
                continue
            ref_mod,aux_mod = reference_forward(model,phi,x,eps,factor,**extra)
            actual_mod = model.forward(phi,x,eps,factor,**extra)
            checks.compare(name+'_'+mode+'_forward',actual_mod,ref_mod)
            v,g = model.loss_grad(phi,x,y,eps,factor,**extra)
            ng = central_gradient(lambda p:np.mean((reference_forward(model,p,x,eps,factor,**extra)[0]-y[:,None])**2),phi)
            checks.compare(name+'_'+mode+'_all_gradients',g,ng,atol=1.e-8,rtol=3.e-5)
            separate_gradient_coefficients += len(phi)
        context = x[::-1].copy()
        checks.compare(name+'_shuffled_context_reference',
            model.forward(phi,x,eps,factor,context=context),
            reference_forward(model,phi,x,eps,factor,context=context)[0])
        chunks = [model.forward(phi,x[:2],eps[:2],factor[:2]),
                  model.forward(phi,x[2:],eps[2:],factor[2:])]
        checks.compare(name+'_batch_split',np.concatenate(chunks),actual)
        perm = np.array([3,0,4,1,2])
        checks.compare(name+'_batch_permutation',model.forward(phi,x[perm],eps[perm],factor[perm]),actual[perm])
        assert model.theta0.tobytes() == frozen_before
        assert not model.theta0.flags.writeable and not model.caps.flags.writeable
        assert not model.static_features.flags.writeable
        invariants.append(dict(model=name,n_params=model.n_params,base_frozen=True,
                              bounds=True,output_bias_frozen=True))

    # Parameter budgets are computed independently from each declared tensor shape.
    counts = []
    for width in [16,64,256]:
        big_spec = production.BaseSpec(8,width)
        big_theta = production.base_init(big_spec,2)
        for family,rank,conditioned,h,expected in [
            ('asymmetric',4,True,4,130),('symmetric',4,True,4,130),
            ('asymmetric',0,True,4,110),('symmetric',0,True,4,110),
            ('asymmetric',4,False,4,98),('deterministic',0,True,8,129)]:
            model = production.QuantileWeightModel(big_spec,big_theta,family=family,
                        rank=rank,conditioned=conditioned,hgen=h)
            assert model.n_params == expected
            assert model.metadata()['stored_parameters'] == big_spec.P+expected
            counts.append(dict(width=width,family=family,rank=rank,conditioned=conditioned,
                               base_params=big_spec.P,learned_params=expected,
                               stored_information_parameters=big_spec.P+expected,
                               cached_derived_features=model.static_features.size))

    # Fixed endpoints are not used: arbitrarily narrow, nonzero-location support
    # can be represented without adding an entropy reward or variance floor.
    model = production.QuantileWeightModel(spec,theta,rank=2,hgen=3,kappa=.2)
    phi = model.init(43)
    p = model.views(phi)
    p['wo'][:,:10] = 0.
    p['bo'][:10] = np.r_[np.log(.85),np.full(8,-35.),np.log(.15)]
    narrow = model.distribution(phi,x)
    span_over_cap = (narrow['knots'][...,-1]-narrow['knots'][...,0])/model.caps
    assert span_over_cap.max() < 1.e-10
    checks.compare('nonzero_location_narrow_support',narrow['mean'],
                   np.broadcast_to(.7*model.caps,narrow['mean'].shape),atol=1.e-12)
    p['bo'][1:9] = -1000.
    degenerate = model.distribution(phi,x)
    assert np.isfinite(degenerate['knots']).all()
    collapsed_gaps = int((np.diff(degenerate['knots'],axis=-1)==0).sum())

    # A reproducible nonsymmetric density with two separated, narrow bins.
    probs = np.array([.1,.1,.01,.1,.18,.1,.01,.1,.2,.1])
    assert abs(probs.sum()-1) < 1.e-15
    p['bo'][:10] = np.log(probs)
    shaped = model.distribution(phi,x[:1])
    gaps = np.diff(shaped['knots'][0,0])
    densities = (1./8)/gaps
    assert densities[1] > 9.9*max(densities[0],densities[2])
    assert densities[5] > 9.9*max(densities[4],densities[6])
    assert np.ptp(shaped['knots'][0,0]+shaped['knots'][0,0,::-1]) > .01*model.caps[0]
    midpoint_values = reference_quantile(shaped['knots'],
                       np.broadcast_to(((np.arange(8)+.5)/8)[None,:,None],(1,8,spec.J)))
    checks.compare('shaped_quantile_mean',shaped['mean'],midpoint_values.mean(axis=1))

    # Statistical sampler check: an explicitly constructed +2/-2/+2 loading
    # produces known Gaussian correlations and still-uniform marginal uniforms.
    s = production.BaseSpec(1,1)
    t = production.base_init(s,8)
    sampler = production.QuantileWeightModel(s,t,rank=1,hgen=1,kappa=.1)
    phi = sampler.init(4)
    p = sampler.views(phi)
    p['wc'][:] = 0.;p['wm'][:] = 0.;p['bh'][:] = 0.;p['wo'][:] = 0.
    p['wm'][3,0] = np.arctanh(.5)
    p['wm'][4,0] = -np.arctanh(.5)
    p['wm'][5,0] = np.arctanh(.5)
    p['wo'][0,10] = 4.
    sample_count = 200000
    eps_stat = rng.normal(size=(1,sample_count,s.J))
    g_stat = rng.normal(size=(1,sample_count,1))
    _,a = sampler.forward(phi,np.zeros((1,1)),eps_stat,g_stat,return_aux=True)
    _,ind = sampler.forward(phi,np.zeros((1,1)),eps_stat,g_stat,independent=True,return_aux=True)
    checks.compare('sampler_loading_fixture',a['b'][0,:,0],np.array([2.,-2.,2.]))
    corr = np.corrcoef(a['z'][0],rowvar=False)
    expected_corr = np.array([[1.,-.8,.8],[-.8,1.,-.8],[.8,-.8,1.]])
    checks.compare('copula_expected_correlation_MC',corr,expected_corr,atol=.012,rtol=0.)
    checks.compare('independent_correlation_MC',np.corrcoef(ind['z'][0],rowvar=False),np.eye(3),atol=.012,rtol=0.)
    checks.compare('copula_normalized_variance_MC',a['z'][0].var(axis=0),np.ones(3),atol=.015,rtol=0.)
    ks = []
    for kind,aux in [('linked',a),('independent',ind)]:
        for j in range(s.J):
            statistic = float(kstest(aux['uniforms'][0,:,j],'uniform').statistic)
            assert statistic < .006, (kind,j,statistic)
            ks.append(dict(kind=kind,coordinate=j,ks_statistic=statistic,threshold=.006,n=sample_count))
    checks.compare('independence_preserves_quantile_knots',a['knots'],ind['knots'],atol=0.,rtol=0.)

    zero = production.QuantileWeightModel(spec,theta,kappa=0.)
    zero_phi = zero.init(1)
    checks.compare('zero_cap_is_base',zero.forward(zero_phi,x,eps,rng.normal(size=(len(x),4,4))),
                   np.repeat(reference_base(theta,x,2,2)[:,None],4,axis=1))
    edge = production.QuantileWeightModel(production.BaseSpec(1,1),np.zeros(4))
    checks.compare('zero_base_scale_floor',edge.caps,np.full(3,.05*.001),atol=0.,rtol=0.)

    result = dict(passed=True,scope='Independent reference forward and gradients on reduced model; sampler and metadata/count invariants.',
        source_hashes={'core_v2.py':sha256(ROOT/'core_v2.py')},
        verifier_sha256=sha256(__file__),
        python=platform.python_version(),numpy=np.__version__,dtype='float64',
        base_gradient_coefficients=len(theta),model_gradient_coefficients=gradient_coefficients,
        additional_mean_or_independent_gradient_coefficients=separate_gradient_coefficients,
        reduced_model=dict(input_dimension=2,hidden_width=2,base_params=9,generator_hidden_width=3,factor_rank_max=2,bins=8),
        checks=checks.records,invariants=invariants,parameter_budgets=counts,ks_uniform_checks=ks,
        narrow_support=dict(maximum_span_over_cap=float(span_over_cap.max()),
                            float64_zero_gaps_under_logit_minus1000=collapsed_gaps,
                            note='Floating-point collapse may create tied knots. This is recorded, not hidden by a variance floor.'),
        conditional_density_fixture=dict(bin_densities=densities.tolist(),nonadjacent_high_density_bins=[1,5]),
        wall_seconds=time.perf_counter()-started)
    CHECKS.mkdir(exist_ok=True)
    (CHECKS/'core_acceptance.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result


def reference_base_gradient(theta, x, y, d, m):
    """Independent direct chain rule for the simple tanh network."""
    w = theta[:m*d].reshape(m,d)
    bias = theta[m*d:m*(d+1)]
    out = theta[m*(d+1):m*(d+2)]
    hidden = np.tanh(x@w.T+bias)
    error = hidden@out+theta[-1]-y
    dy = 2*error/len(y)
    dh = dy[:,None]*out[None,:]*(1-hidden**2)
    grad = np.r_[(dh.T@x).reshape(-1),dh.sum(axis=0),hidden.T@dy,dy.sum()]
    return float(np.mean(error**2)),grad


def state_compare(log, name, a, b):
    for key in ['phi','adam_m','adam_v','initial_phi','best_phi','best_adam_m',
                'best_adam_v','history']:
        log.compare(name+'_'+key,a[key],b[key],atol=0.,rtol=0.)
    for key in ['step','task','seed','stream_role','best_step','best_val','last_train_loss']:
        assert a[key] == b[key], (name,key,a[key],b[key])
    for key in ['batch','eps','g']:
        assert a['rng'][key].bit_generator.state == b['rng'][key].bit_generator.state
    assert a['best_rng'] == b['best_rng']


def runner_acceptance():
    """Small real updates only; no pilot model training or test selection."""
    import core_v2 as production
    import run_pilot_v2 as runner
    from threadpoolctl import threadpool_limits
    started = time.perf_counter()
    checks = ComparisonLog()
    expected_sources = {
        'core_v2.py':'a5e155d1188cb6a9f3ec3788ac9ec84e64364d5ff306c2512b1ea59b61d94211',
        'run_pilot_v2.py':'8a5ee88078babbe57293ccb8681a954b16f5ff8b6d1811ba8fa95a539ddf62c6',
        'PROTOCOL.md':'f6acad142549e3954fc381d926b5f98cb478c5a1c05a6db8061b297cf5076f6d',
    }
    assert runner.source_hashes() == expected_sources, 'Unreviewed source changes'
    cfg = runner.training_config()
    for key,value in {'steps':4000,'batch':16,'train_draws':4,'validation_draws':16,
                      'validation_every':100,'gradient_l2_cap':5.,'adam_epsilon':1.e-8}.items():
        assert cfg[key] == value
    checks.compare('cosine_start',runner.learning_rate(1),.003,atol=1.e-17,rtol=0.)
    checks.compare('cosine_end',runner.learning_rate(4000),.0003,atol=1.e-17,rtol=0.)

    # Independent reconstruction of all data and transformations, using a check
    # seed outside the three development seeds; these are not pilot outcomes.
    task,seed = 'quartic8',909
    data = runner.dataset(task,seed)
    for task_name,task_index in [('quartic8',0),('sine8',1)]:
        actual_data = runner.dataset(task_name,seed)
        raw = {}
        for split,n,stream in [('train',1024,0),('val',512,1),('iid',2048,2),('ood',1024,3)]:
            rng = np.random.default_rng(np.random.SeedSequence([20261204,task_index,seed,stream]))
            u = rng.uniform(-1.,1.,(n,8))
            if split == 'ood':
                u[:,0] = rng.uniform(1.,1.25,n)*rng.choice(np.array([-1.,1.]),n)
            if task_name == 'quartic8':
                y = sum(a*u[:,j]**4 for j,a in enumerate([1.,.8,.6,.4,.2,.3,.5,.7]))
                y += .4*(u[:,0]*u[:,1]-u[:,2]*u[:,3]+u[:,4]*u[:,5]-u[:,6]*u[:,7])
            else:
                y = np.sin(np.pi*u[:,0])*np.cos(np.pi*u[:,1])
                y += .5*np.sin(np.pi*u[:,2])*np.cos(np.pi*u[:,3])
                y += .35*np.sin(np.pi*(u[:,4]+u[:,5]))+.25*u[:,6]*u[:,7]
            raw[split] = (u,y)
            checks.compare(task_name+'_'+split+'_raw_input',actual_data['raw_u_'+split],u,atol=0.,rtol=0.)
            checks.compare(task_name+'_'+split+'_raw_target',actual_data['raw_y_'+split],y)
        mu_x,sd_x = raw['train'][0].mean(axis=0),raw['train'][0].std(axis=0)
        mu_y,sd_y = raw['train'][1].mean(),raw['train'][1].std()
        for name,value in [('mu_x',mu_x),('sd_x',sd_x),('mu_y',mu_y),('sd_y',sd_y)]:
            checks.compare(task_name+'_train_only_'+name,actual_data[name],value)
        for split,(u,y) in raw.items():
            checks.compare(task_name+'_'+split+'_standardized_input',actual_data['x_'+split],(u-mu_x)/sd_x)
            checks.compare(task_name+'_'+split+'_standardized_target',actual_data['y_'+split],(y-mu_y)/sd_y)
    # Smaller data is only for implementation checks, with the same normalization.
    small = {k:v.copy() for k,v in data.items()}
    for suffix,n in [('train',48),('val',19)]:
        for prefix in ['x_','y_','raw_u_','raw_y_']:
            small[prefix+suffix] = small[prefix+suffix][:n].copy()
    spec = production.BaseSpec(8,2)
    theta = production.base_init(spec,911)
    base = runner.BaseModel(spec)
    raised = {k:v.copy() for k,v in small.items()}
    raised['y_train'] += 1000.
    base_state = runner.initialize_state(base,theta,raised,task,seed)
    expected_phi = theta.copy(); em=np.zeros_like(theta); ev=np.zeros_like(theta)
    batch_rng = np.random.default_rng(np.random.SeedSequence([20261204,0,seed,30]))
    clip_norms=[]
    for step in range(1,4):
        ix = batch_rng.integers(0,len(raised['x_train']),16)
        _,eg = reference_base_gradient(expected_phi,raised['x_train'][ix],raised['y_train'][ix],8,2)
        norm=np.linalg.norm(eg);clip_norms.append(float(norm));assert norm>5.
        eg*=5./norm
        em=.9*em+.1*eg;ev=.999*ev+.001*eg**2
        lr=.0003+(.003-.0003)*.5*(1+np.cos(np.pi*(step-1)/3999))
        expected_phi-=lr*(em/(1-.9**step))/(np.sqrt(ev/(1-.999**step))+1.e-8)
        runner.advance(base_state,base,raised,step)
        for name,observed,expected in [('phi',base_state['phi'],expected_phi),
                                      ('adam_m',base_state['adam_m'],em),
                                      ('adam_v',base_state['adam_v'],ev)]:
            checks.compare('independent_adam_clipped_step'+str(step)+'_'+name,observed,expected,
                           atol=2.e-13,rtol=2.e-12)

    qmodel = production.QuantileWeightModel(spec,theta,kappa=.05,hgen=4,rank=4)
    phi = qmodel.init(913)+np.random.default_rng(914).normal(0.,.06,qmodel.n_params)
    state = runner.initialize_state(qmodel,phi,small,task,seed)
    orig = copy.deepcopy(state)
    # Validation evaluates loss before averaging, with fixed independent streams.
    val_eps = np.random.default_rng(np.random.SeedSequence([20261204,0,seed,40])).normal(size=(19,16,spec.J))
    val_g = np.random.default_rng(np.random.SeedSequence([20261204,0,seed,41])).normal(size=(19,16,4))
    val_ref = reference_forward(qmodel,phi,small['x_val'],val_eps,val_g)[0]
    checks.compare('validation_expected_one_draw_loss',state['best_val'],np.mean((val_ref-small['y_val'][:,None])**2))
    wrong = np.mean((val_ref.mean(axis=1)-small['y_val'])**2)
    assert abs(wrong-state['best_val']) > 1.e-10, 'Fixture must distinguish loss-before-average'
    runner.validation_loss(qmodel,phi,small,task,seed)
    runner.validation_loss(qmodel,phi,small,task,seed)
    state_compare(checks,'validation_does_not_advance_training_rng',state,orig)

    # Stream pairing is exact across cap and dependence choices of equal J.
    e_rng = np.random.default_rng(np.random.SeedSequence([20261204,0,seed,31]))
    g_rng = np.random.default_rng(np.random.SeedSequence([20261204,0,seed,32]))
    b_rng = np.random.default_rng(np.random.SeedSequence([20261204,0,seed,30]))
    ix = b_rng.integers(0,48,16)
    eps = e_rng.normal(size=(16,4,spec.J));g=g_rng.normal(size=(16,4,4))
    ref = reference_forward(qmodel,phi,small['x_train'][ix],eps,g)[0]
    loss,grad = qmodel.loss_grad(phi,small['x_train'][ix],small['y_train'][ix],eps,g)
    checks.compare('training_expected_one_draw_loss',loss,np.mean((ref-small['y_train'][ix,None])**2))
    cg=grad*min(1.,5./np.linalg.norm(grad))
    expected=phi-.003*cg/(np.abs(cg)+1.e-8)
    runner.advance(state,qmodel,small,1)
    checks.compare('quantile_first_adam_step',state['phi'],expected)
    assert state['rng']['batch'].bit_generator.state==b_rng.bit_generator.state
    assert state['rng']['eps'].bit_generator.state==e_rng.bit_generator.state
    assert state['rng']['g'].bit_generator.state==g_rng.bit_generator.state
    paired = production.QuantileWeightModel(spec,theta,kappa=.1,hgen=4,rank=0)
    paired_state = runner.initialize_state(paired,paired.init(915),small,task,seed)
    runner.advance(paired_state,paired,small,1)
    assert paired_state['rng']['batch'].bit_generator.state==state['rng']['batch'].bit_generator.state
    assert paired_state['rng']['eps'].bit_generator.state==state['rng']['eps'].bit_generator.state

    directory=CHECKS/'runner_independent';directory.mkdir(exist_ok=True)
    full=runner.initialize_state(qmodel,phi,small,task,seed)
    split=runner.initialize_state(qmodel,phi,small,task,seed)
    frozen=qmodel.theta0.tobytes()
    with threadpool_limits(limits=1):
        runner.advance(full,qmodel,small,103)
        runner.advance(split,qmodel,small,73)
        runner.save_checkpoint(directory/'step73.npz',qmodel,split,small,{'check':'restart'})
        loaded_model,loaded,saved=runner.load_checkpoint(directory/'step73.npz')
        state_compare(checks,'checkpoint_immediate_roundtrip',split,loaded)
        runner.advance(loaded,loaded_model,small,103)
    state_compare(checks,'uninterrupted_vs_serialized_73_to_103',full,loaded)
    assert qmodel.theta0.tobytes()==frozen and loaded_model.theta0.tobytes()==frozen
    assert not loaded_model.theta0.flags.writeable
    assert [r[0] for r in full['history']]==[0,100]
    best_index=int(np.argmin(np.asarray(full['history'])[:,1]))
    assert full['best_step']==full['history'][best_index][0]
    checks.compare('selected_val_matches_earliest_minimum',full['best_val'],min(r[1] for r in full['history']),atol=0.,rtol=0.)
    checks.compare('selected_checkpoint_validation_recomputed',full['best_val'],
                   runner.validation_loss(qmodel,full['best_phi'],small,task,seed))
    assert json.loads(str(saved['training_config']))==cfg
    assert json.loads(str(saved['source_hashes']))==expected_sources
    assert str(saved['data_fingerprint_sha256'])==runner.data_hash(small)

    # Test-set contents cannot change the training trajectory or selection.
    poisoned={k:v.copy() for k,v in small.items()}
    for split_name in ['iid','ood']:
        for prefix in ['x_','y_','raw_u_','raw_y_']:
            poisoned[prefix+split_name][...] = np.nan
    poison_state=runner.initialize_state(qmodel,phi,poisoned,task,seed)
    runner.advance(poison_state,qmodel,poisoned,103)
    state_compare(checks,'test_features_and_targets_never_consumed',full,poison_state)

    # Both wrapper models retain their exact functional meaning across serialization.
    res=runner.ResidualModel(spec,theta,3)
    rp=production.base_init(res.residual_spec,916)
    ref_res=reference_base(theta,small['x_train'],8,2)+reference_base(rp,small['x_train'],8,3)
    checks.compare('residual_independent_forward',res.forward(rp,small['x_train'])[:,0],ref_res)
    rv,rg=res.loss_grad(rp,small['x_train'],small['y_train'])
    nv,ng=reference_base_gradient(rp,small['x_train'],small['y_train']-reference_base(theta,small['x_train'],8,2),8,3)
    checks.compare('residual_independent_gradient',rg,ng)
    checks.compare('residual_independent_loss',rv,nv)
    for label,model,initial in [('base',base,theta),('residual',res,rp),('quantile',qmodel,phi)]:
        zero_state=runner.initialize_state(model,initial,small,task,seed)
        path=directory/(label+'_zero.npz')
        runner.save_checkpoint(path,model,zero_state,small)
        rm,rs,rc=runner.load_checkpoint(path)
        state_compare(checks,label+'_zero_state_serialization',zero_state,rs)
        assert rs['last_train_loss'] is None
        if label=='quantile':
            expected_pred=reference_forward(model,initial,small['x_train'][:2],eps[:2],g[:2])[0]
            actual_pred=rm.forward(rs['phi'],small['x_train'][:2],eps[:2],g[:2])
        else:
            expected_pred=model.forward(initial,small['x_train'][:2])
            actual_pred=rm.forward(rs['phi'],small['x_train'][:2])
        checks.compare(label+'_loaded_predictions',actual_pred,expected_pred)

    result=dict(passed=True,sources=expected_sources,verifier_sha256=sha256(__file__),
                scope='Independent data/standardization/Adam/validation and serialized continuation checks on reduced models; no scientific pilot outcomes.',
                checks=checks.records,gradient_clip_fixture_norms=clip_norms,
                restart=dict(save_step=73,stop_step=103,validation_step=100,input_dimension=8,hidden_width=2,
                             batch=16,train_draws=4,validation_draws=16,all_parameters_and_rngs_bitwise_identical=True),
                checking_seed=seed,development_seeds_not_used=True,
                training_config=cfg,wall_seconds=time.perf_counter()-started)
    (CHECKS/'runner_acceptance.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    prior=json.loads((CHECKS/'core_acceptance.json').read_text())
    assert prior['passed'] and prior['source_hashes']['core_v2.py']==expected_sources['core_v2.py']
    gate=dict(passed=True,sources=expected_sources,verifier_sha256=sha256(__file__),
              core_acceptance_sha256=sha256(CHECKS/'core_acceptance.json'),
              runner_acceptance_sha256=sha256(CHECKS/'runner_acceptance.json'),
              scope='Source-bound implementation acceptance only, not evidence of scientific improvement.',
              core_checks=len(prior['checks']),runner_checks=len(checks.records))
    (CHECKS/'implementation_acceptance.json').write_text(json.dumps(gate,indent=2,allow_nan=False)+'\n')
    runner.acceptance_gate()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--acceptance',action='store_true')
    parser.add_argument('--runner',action='store_true')
    args = parser.parse_args()
    if not args.acceptance and not args.runner:
        parser.error('Specify --acceptance and/or --runner')
    if args.acceptance:
        result = core_acceptance()
        print(json.dumps({k:result[k] for k in ['passed','source_hashes',
            'model_gradient_coefficients','additional_mean_or_independent_gradient_coefficients','wall_seconds']}))
    if args.runner:
        result=runner_acceptance()
        print(json.dumps({k:result[k] for k in ['passed','sources','wall_seconds']}))


if __name__ == '__main__':
    main()
