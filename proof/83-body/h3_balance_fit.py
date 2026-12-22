"""Front-only angular fits. Keep the colour and measurement inputs immutable."""
import numpy as np
from h3_body import digest
from h3_range_balance import dependencies, solve_base
import h3_capture_front as source

METHODS = {
    "angles": ("Triangle fit", "Fit both triangle directions against the four-offset depth, then restore local detail."),
    "balance": ("Two depths", "Share the broad position change between the original and the four-offset depth. Keep the same directions and detail."),
}


def prepare(cache, solver, frame, pins, token, *, use_bias):
    """Cache the expensive body solve independently of fine-scale tests."""
    def stage(path):
        heights, trace = solve_base(solver, source.read_front(solver.spec).view, use_bias=use_bias)
        np.save(path/"range.npy", heights, allow_pickle=False)
        return dict(costs=trace, useBias=use_bias)
    deps = dict(code=dependencies(), samples=token, camera=frame, source=pins, useBias=use_bias)
    path, info = cache.stage("Angular depth", deps, stage)
    return np.load(path/"range.npy", allow_pickle=False), dict(key=path.name, info=info)


def build(cache, photo, solver, frame, pins, evidence, token, method):
    import h3_capture_review as front

    def solve(photo, method):
        solver.initial, meta = prepare(cache, solver, frame, pins, token, use_bias=method=="balance")
        model,support,z,details = solver.solve(photo,"confirm")
        details.update(method=method, angular=meta)
        return model,support,z,details

    code = dict(dependencies(), wrapper=digest(source.HERE/"h3_balance_fit.py"))
    trial = dict(dependencies=dict(code=code,samples=token),description=METHODS[method])
    return front.build(cache,photo,frame,pins,evidence,method,evidence["view"],trial=trial,solver=solve)
