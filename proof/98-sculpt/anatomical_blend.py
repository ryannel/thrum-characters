"""Cross-camera light prediction from a local basis of anatomical details."""

import argparse
import time
import numpy as np
from harness.surface import dot
from base import normals, ramp
from multires import limit
from target import HOME, digest, write
from harness.anatomical import LocalMixture, contrast
from harness.radiance import LightRelief
from harness.fair import metric
from anatomical_evidence import reload
from anatomical_trial import audit, bank_data, options


def compare(
    model,
    obs,
    patterns,
    basis,
    cavity,
    radius,
    noise,
    bias,
    upper,
    power,
    conditions=(),
):
    h = basis["v"]
    q = basis["q"]
    mass = metric(h, q)[1]
    area = basis["area"] * mass[:, None]
    mix = LocalMixture(h, q, patterns, radius * 0.001)
    operators = {}
    weights = {}
    for name, p in obs.items():
        w = p["confidence"] * np.clip(p["facing"], 0, 1) ** power
        A = model.operator(p["derivative"], cavity)
        mix.add(name, A, p["residual"], w)
        operators[name] = A
        weights[name] = w
    opts = dict(noise=noise, bias=bias, upper=upper)
    K = mix.solve(**opts)
    x = (mix.heights * K).sum(1)
    results = {}
    exact = {}
    # The incoming patch is already on the subdivision limit. Measure the
    # actual change after the patch passes through its last limit stencil.
    # No motion exists near the open edge of this patch.
    scales = np.array([0.50, 1.0, 1.5, 2.0, 2.5])
    n = normals(h, q)
    for key in obs:
        y = obs[key]["residual"]
        w = weights[key]
        # A local shape inferred from this view can leak it into the mixture.
        # Remove that column from the solve, not just the input light sample.
        if conditions and len(conditions) != len(patterns):
            raise ValueError("One condition per proposal is required")
        removed = tuple(i for i, view in enumerate(conditions) if view == key)
        height = mix.offset(exclude=key, disabled=removed, **opts)
        omitted = operators[key] @ height
        fitted = operators[key] @ x

        def error(delta):
            return area.T @ (w * abs(delta))

        edit = limit(height[:, None] * n, q)
        predicted = [error(y)]
        for amount in scales:
            norm = normals(h + edit * amount, q)
            value = dot(norm - n, obs[key]["derivative"]) + 36.0 * dot(edit, n) * amount
            predicted.append(error(y - value))
        exact[key] = np.column_stack(predicted)
        results[key] = np.column_stack(
            [error(y), error(y - omitted), error(y - fitted), area.T @ w]
        )
    total = sum(results.values())
    ratios = total[:, 1:3] / np.maximum(1.0e-10, total[:, :1])
    accu = sum(exact.values())
    impact = accu[:, 1:] / np.maximum(accu[:, :1], 1.0e-10)
    return x, dict(
        amplitudes=scales.tolist(),
        limit_error=impact.round(6).tolist(),
        error=ratios.round(6).tolist(),
        views={k: r.tolist() for k, r in results.items()},
        gains=((area.T @ K) / area.sum(0)[:, None]).round(3).tolist(),
    )


def compute(
    label,
    bank="public2",
    exposure="litinput",
    width=14.0,
    denoise=2.4,
    cap=2.2,
    radius=32.0,
    noise=0.009,
    bias=0.24,
    upper=1.0,
    power=2.0,
    cavity=36.0,
):
    options_record = locals().copy()
    started = time.monotonic()
    out, src = HOME / label, HOME / bank
    if out == src:
        raise ValueError("Use a new label")
    out.mkdir(exist_ok=True, parents=True)
    meta, layer, basis = bank_data(bank)
    obs = reload(exposure, meta["parent"], basis["idx"])
    info = {k: meta[k] for k in ("parent", "fingerprint", "source", "level", "regions")}
    info.update(
        bank=bank,
        correspondence=digest(src / "anatomy.json"),
        light=digest(HOME / exposure / "exposure.json"),
        parameters=options_record,
        variants={},
        prediction={},
    )
    v, q = basis["v"], basis["q"]
    model = LightRelief(v, q)
    choices = dict(options(src, basis, width, denoise, cap))
    current = contrast(v, q, basis["area"].sum(1), 0.01, 0.0025, 0.0018)
    fine = contrast(v, q, basis["area"].sum(1), 0.005, 0.0015, 0.0009)
    targets = {
        "native": [current, fine],
        "guides": [choices["female"], choices["male"]],
        "mixture": [current, fine, choices["female"], choices["male"]],
    }
    tests = []
    for name, patterns in targets.items():
        d, record = compare(
            model, obs, patterns, basis, cavity, radius, noise, bias, upper, power
        )
        tests.append((name, d))
        if name == "mixture":
            errors = np.array(record["limit_error"])
            gain = np.array(record["amplitudes"])[errors.argmin(axis=1)] * ramp(
                0.998, 0.980, errors.min(1)
            )
            alpha = (basis["area"] @ gain) / np.maximum(0.05, basis["area"].sum(1))
            tests.append(("supported", 0.00155 * np.tanh(d * alpha / 0.00155)))
            record["chosen"] = gain.round(5).tolist()
        info["prediction"][name] = record
        print(name, np.round(np.array(record["error"])[:, 0], 3), flush=True)
    audit(out, info, layer, basis, tests, exposure)
    info["seconds"] = time.monotonic() - started
    write(out / "trial.json", info)
    print("seconds", info["seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--label", required=True)
    cli.add_argument("--bank", default="public2")
    cli.add_argument("--exposure", default="litinput")
    for key, d in [
        ("width", 14.0),
        ("denoise", 2.4),
        ("cap", 2.2),
        ("radius", 32.0),
        ("noise", 0.009),
        ("bias", 0.24),
        ("upper", 1.0),
        ("power", 2.0),
        ("cavity", 36.0),
    ]:
        cli.add_argument("--" + key, type=float, default=d)
    compute(**vars(cli.parse_args()))
