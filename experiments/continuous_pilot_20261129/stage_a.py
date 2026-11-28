"""Stage-A analytic/numerical controls, independent of the neural-net core.

All quantities are dimensionless. A construction is not a trained NN result.
Toy optimizers use bounded raw coefficients and deterministic quadrature; their
scope is reported explicitly rather than counted among the planned NN fits.
"""
from __future__ import annotations

import argparse
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import scipy
from scipy.integrate import quad
from scipy.optimize import minimize
from scipy.special import expit, roots_legendre


def potential(w):
    return (w * w - 1.0) ** 2 * (1.0 + 3.0 * w * w)


def potential_grad(w):
    return 18.0 * w**5 - 20.0 * w**3 + 2.0 * w


def normal_quadrature(n):
    """Gauss-Legendre on [-8,8], with unnormalized Gaussian tail mass <2e-15."""
    x, w = roots_legendre(n)
    x = 8.0 * x
    w = 8.0 * w * np.exp(-0.5 * x * x) / np.sqrt(2.0 * np.pi)
    return x, w


def centered_potential_risk_grad(raw, z, weight):
    radius = expit(raw[0])
    scale = np.logaddexp(0.0, raw[1])
    t = np.tanh(scale * z)
    w = radius * t
    d = potential_grad(w)
    risk = float(weight @ potential(w))
    grad = np.array([
        weight @ (d * w * (1.0 - radius)),
        weight @ (d * radius * (1.0 - t * t) * z * expit(raw[1])),
    ])
    return risk, grad


def input_coupling_risk_grad(raw, z1, z2, weight, conditional=True):
    """w1=tanh(a z1); w2=tanh(b x z1+c z2), x is balanced +/-1.

    By symmetry the conditional risk equals its x=+1 branch. In the
    unconditional arm, averaging y=+1/-1 removes the linear prediction term.
    c is positive at finite raw coefficients, so draws have two-dimensional
    continuous support. The cap is one, not a small-weight perturbation claim.
    """
    a, b, c = np.logaddexp(0.0, raw[0]), raw[1], np.logaddexp(0.0, raw[2])
    w1 = np.tanh(a * z1)
    w2 = np.tanh(b * z1 + c * z2)
    pred = w1 * w2
    if conditional:
        loss = (pred - 1.0) ** 2
        d = 2.0 * (pred - 1.0)
    else:
        loss = pred**2 + 1.0
        d = 2.0 * pred
    grad = np.array([
        np.sum(weight * d * w2 * (1.0 - w1 * w1) * z1 * expit(raw[0])),
        np.sum(weight * d * w1 * (1.0 - w2 * w2) * z1),
        np.sum(weight * d * w1 * (1.0 - w2 * w2) * z2 * expit(raw[2])),
    ])
    return float(np.sum(weight * loss)), grad


def central_grad(fun, x, step=1e-5):
    grad = np.zeros_like(x)
    for j in range(len(x)):
        left, right = x.copy(), x.copy()
        left[j] -= step
        right[j] += step
        grad[j] = (fun(right)[0] - fun(left)[0]) / (2.0 * step)
    return grad


def run(output_dir):
    start = time.perf_counter()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(np.random.SeedSequence([20261129, 991, 0]))
    moments = {
        k: (1 - Fraction(4, 5) ** (2 * k + 1)) / (Fraction(1, 5) * (2 * k + 1))
        for k in (1, 2, 3)
    }
    m2, m4, m6 = [moments[k] for k in (1, 2, 3)]
    exact = {
        "convex_noise_penalty": float(m2),
        "nonconvex_local_minimum": float(3 * m6 - 5 * m4 + m2 + 1),
        "coordinated_product": float(m4 - 2 * m2 + 1),
        "independent_product": float(m2 * m2 + 1),
        "input_conditioned_coupling": float(m4 - 2 * m2 + 1),
        "unconditional_same_coupling": float(m4 + 1),
    }
    n = 200_000
    signs = rng.choice(np.array([-1.0, 1.0]), size=n)
    z = signs * rng.uniform(0.8, 1.0, size=n)
    z2 = rng.choice(np.array([-1.0, 1.0]), size=n) * rng.uniform(0.8, 1.0, size=n)
    xsign = rng.choice(np.array([-1.0, 1.0]), size=n)
    cases = {
        "convex_noise_penalty": z**2,
        "nonconvex_local_minimum": potential(z),
        "coordinated_product": (z * z - 1.0) ** 2,
        "independent_product": (z * z2 - 1.0) ** 2,
        "input_conditioned_coupling": (z * (xsign * z) - xsign) ** 2,
        "unconditional_same_coupling": (z * z - xsign) ** 2,
    }
    numerical = {
        "convex_noise_penalty": quad(lambda t: t*t/0.2, 0.8, 1, epsabs=1e-13)[0],
        "nonconvex_local_minimum": quad(lambda t: potential(t)/0.2, 0.8, 1, epsabs=1e-13)[0],
        "coordinated_product": quad(lambda t: (t*t-1)**2/0.2, 0.8, 1, epsabs=1e-13)[0],
        "independent_product": float(m2)**2 + 1,
        "input_conditioned_coupling": quad(lambda t: (t*t-1)**2/0.2, 0.8, 1, epsabs=1e-13)[0],
        "unconditional_same_coupling": quad(lambda t: (t**4+1)/0.2, 0.8, 1, epsabs=1e-13)[0],
    }
    rows = []
    for name, losses in cases.items():
        mean = float(losses.mean())
        se = float(losses.std(ddof=1) / np.sqrt(n))
        rows.append({
            "case": name, "exact_expected_loss": exact[name],
            "numerical_integral": numerical[name],
            "integral_abs_error": abs(numerical[name]-exact[name]),
            "mc_mean_loss": mean, "mc_se": se,
            "mc_standardized_error": abs(mean-exact[name])/se,
            "draws": n, "status": "PASS" if abs(mean-exact[name]) < 5*se and abs(numerical[name]-exact[name]) < 1e-11 else "FAIL",
        })

    # Separate small learning demonstrations. No trial is hidden or selected.
    zq, wq = normal_quadrature(2048)
    gradient_checks = {}
    probe = np.array([0.2, 0.3])
    f = lambda p: centered_potential_risk_grad(p, zq, wq)
    gradient_checks["centered_potential"] = float(np.max(np.abs(f(probe)[1]-central_grad(f,probe))))
    learners = []
    for name, radius, scale in [("small_radius_scale_one", 0.2, 1.0), ("large_radius_large_scale", 0.8, 2.0), ("large_radius_scale_one", 0.8, 1.0)]:
        raw = np.array([np.log(radius/(1-radius)), np.log(np.expm1(scale))])
        result = minimize(f, raw, jac=True, method="L-BFGS-B", bounds=[(-12,12)]*2,
                          options={"maxiter":1000,"ftol":1e-14,"gtol":1e-10})
        rf, af = expit(result.x[0]), np.logaddexp(0, result.x[1])
        integral = quad(lambda u: potential(rf*np.tanh(af*u))*np.exp(-u*u/2)/np.sqrt(2*np.pi),
                        -10, 10, epsabs=1e-11, epsrel=1e-11)[0]
        learners.append({
            "case": "learned_centered_potential", "initialization": name,
            "initial_risk": f(raw)[0], "final_quadrature_risk": f(result.x)[0],
            "independent_quad_risk": integral, "base_risk":1.0,
            "learned_radius":float(rf), "learned_latent_scale":float(af),
            "raw_initial":raw.tolist(), "raw_final":result.x.tolist(),
            "iterations":int(result.nit), "optimizer_success":bool(result.success),
            "optimizer_message":str(result.message),
            "quadrature_error":abs(integral-f(result.x)[0]),
            "scope":"two-parameter quadrature-trained toy; not neural-network pilot; cap=1; local optimizer and bounded raw coefficients",
        })

    zc, wc = normal_quadrature(512)
    zz1, zz2 = np.meshgrid(zc, zc, indexing="ij")
    ww = wc[:,None]*wc[None,:]
    p = np.array([np.log(np.expm1(1.0)), 0.2, np.log(np.expm1(1.0))])
    for conditional in (True, False):
        f2 = lambda p: input_coupling_risk_grad(p,zz1,zz2,ww,conditional=conditional)
        gradient_checks["conditional_coupling" if conditional else "unconditional_coupling"] = float(np.max(np.abs(f2(p)[1]-central_grad(f2,p))))
        initial = np.array([np.log(np.expm1(1.0)),0.0,np.log(np.expm1(1.0))])
        result = minimize(f2,initial,jac=True,method="L-BFGS-B",bounds=[(-8,8),(-8,8),(-12,8)],
                          options={"maxiter":700,"ftol":1e-13,"gtol":1e-9})
        av,bv,cv=np.logaddexp(0,result.x[0]),result.x[1],np.logaddexp(0,result.x[2])
        normal_density=lambda t: np.exp(-t*t/2)/np.sqrt(2*np.pi)
        def outer(t1):
            def inner(t2):
                pred=np.tanh(av*t1)*np.tanh(bv*t1+cv*t2)
                loss=(pred-1)**2 if conditional else pred*pred+1
                return loss*normal_density(t2)
            return normal_density(t1)*quad(inner,-8,8,epsabs=1e-10,epsrel=1e-10)[0]
        fine_risk=quad(outer,-8,8,epsabs=1e-10,epsrel=1e-10)[0]
        learners.append({
            "case":"learned_input_conditioned_coupling" if conditional else "learned_unconditional_coupling",
            "initialization":"same_a1_b0_c1", "initial_risk":f2(initial)[0],
            "final_quadrature_risk":f2(result.x)[0],"independent_adaptive_quad_risk":fine_risk,
            "quadrature_error":abs(fine_risk-f2(result.x)[0]),
            "base_risk":1.0,"raw_initial":initial.tolist(),"raw_final":result.x.tolist(),
            "a":float(np.logaddexp(0,result.x[0])),"b":float(result.x[1]),"c":float(np.logaddexp(0,result.x[2])),
            "iterations":int(result.nit),"optimizer_success":bool(result.success),
            "optimizer_message":str(result.message),
            "scope":"three-parameter quadrature-trained product model; two balanced contexts; mean-zero continuous weights; cap=1; not generic MLP performance",
        })

    result = {
        "status":"PASS" if all(r["status"]=="PASS" for r in rows) and max(gradient_checks.values())<1e-7 and max(r["quadrature_error"] for r in learners)<1e-5 else "FAIL",
        "type":"analytic_controls_and_separate_toy_learning",
        "construction_controls":rows,
        "exact_moments":{str(2*k):{"rational":str(v),"float":float(v)} for k,v in moments.items()},
        "analytic_local_minimum":{"loss_at_zero":1.0,"first_derivative_at_zero":0.0,"second_derivative_at_zero":2.0,"loss_at_plus_minus_one":0.0},
        "toy_learner_gradient_checks":gradient_checks,"toy_learners":learners,
        "mean_zero_weight_distribution":True,
        "bounds":{"constructed_shell":1.0,"toy_learner":1.0},
        "notes":["Constructed controls and learned toy distributions are separate.",
                 "Numerical precheck detected coarse-quadrature errors (up to 0.0153); training quadrature was increased before the main neural-network experiment. The precheck is retained separately.",
                 "The first two scalar toy initializations vary both radius and latent scale; a third initialization (radius 0.8, scale 1) was added to compare radius while holding scale fixed. None is part of the MLP pilot.",
                 "Single-draw losses are averaged; outputs are never averaged before scoring.",
                 "An unconditional weight distribution on balanced target signs has risk at least 1; this does not establish impossibility for other tasks.",
                 "Toy optimizers can stop in different basins; all specified initializations are reported.",
                 "Quadrature-trained toys are not the planned 48 MLP training trajectories."],
        "python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,
        "wall_seconds":time.perf_counter()-start,
        "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (out/"stage_a_results.json").write_text(json.dumps(result,indent=2)+"\n")
    with (out/"stage_a_controls.csv").open("w",newline="") as fcsv:
        writer=csv.DictWriter(fcsv,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    print(json.dumps(result,indent=2))
    if result["status"]!="PASS":
        raise SystemExit(1)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",default=str(Path(__file__).parent/"checks"))
    args=parser.parse_args()
    run(args.out)
