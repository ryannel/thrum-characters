"""Follow the observed silhouette and extend detail to the edge of five windows."""
from dataclasses import replace
from pathlib import Path
import numpy as np

import h3_balance_contour as contour
import h3_balance_detail as detail
import h3_capture_review as front
from h3_body import HERE, digest
from h3_range_balance import dependencies, repeated_depth, registration_bias
from depth.integration import angular, fringe
from sculpt.sequence import complete

METHODS = {
    "rim": ("Fitted margin", "Continue the slopes into the unsupported strip and follow the colour outline. Protect the original range at large disagreements."),
    "reach": ("Five regions", "Let the face, hands and feet follow directions measured on the same photo, up to the silhouette. Keep every original measured point."),
    "floor": ("Floor check", "Same five regions. Exclude isolated patches with floor colour and upward normals. All exclusions still count as misses."),
}
CHOICE = "floor"


def body(cache, solver, frame, pins, token, v):
    def stage(path):
        repeated = repeated_depth(solver,v)
        z = (repeated+.5*registration_bias(v.z,repeated,v.valid)).astype("f")
        heights,normal = complete(replace(v,z=z))
        q,trace = angular.fit(heights,normal,v.foreground,v.valid,v.camera.scale,
                              original=v.z,gain=22.,passes=8)
        np.save(path/"range.npy",q,allow_pickle=False)
        return dict(costs=trace)

    deps = dict(code=dependencies(),controller=digest(Path(__file__)),samples=token,camera=frame,source=pins)
    path,info = cache.stage("Supported range",deps,stage)
    return np.load(path/"range.npy",allow_pickle=False),dict(key=path.name,info=info)


def candidates(cache, photo, solver, frame, pins, evidence, token, plan):
    # The complete range fit is shared, including any disputed readings.
    # This isolates the effect of removing those points from the silhouette.
    initial,meta = body(cache,solver,frame,pins,token,photo.view)
    fields = detail.directions(solver,plan)
    projection,methods = {},{}
    code = dependencies()
    for path in (Path(__file__),Path(fringe.__file__),Path(contour.__file__),Path(detail.__file__),
                 HERE/"h3_front_margin.py",HERE/"h3_photo_rim.py"):
        code[path.name] = digest(path)

    def solve(proposed, method):
        v = proposed.view
        start = fringe.extend(initial,v.normal,v.foreground,v.valid,v.camera.scale)
        if not np.array_equal(start[v.valid],initial[v.valid]):
            raise ValueError("Measured height moved during boundary extension")
        if method=="rim":
            solver.initial = start
            model,support,z,details = solver.solve(proposed,"confirm")
            model,details["edge"] = contour.trace(v,model,solver.folder)
        else:
            model,support,z,details = detail.refine(solver,proposed,start,fields,length=.008)
        details.update(method=method,angular=meta)
        return model,support,z,details

    for key,label in METHODS.items():
        domain = projection[key] = contour.outline(photo,test_floor=key=="floor")
        excluded = int((photo.view.valid&~domain).sum())
        if key!="floor" and excluded:
            raise ValueError("Do not remove measured support")
        trial = dict(dependencies=dict(code=code,samples=token),description=label)
        methods[key] = front.build(cache,photo,frame,pins,evidence,key,evidence["view"],
                                   trial=trial,solver=solve,projection=domain,excluded=excluded)
    return methods,projection
