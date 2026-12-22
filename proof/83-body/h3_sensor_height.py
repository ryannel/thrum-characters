"""A camera hypothesis from the saved XYZ field, independent of the mesh."""
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy import ndimage

from h3_sample_review import fit, digest, HERE
from h3_front_bias import fit_lens, residual_pixels
from h3_front_observe import angle, unit
from h3_range_balance import dependencies, repeated_depth, registration_bias
from depth.rays import View
from depth.section import Portrait, raster_camera
from depth.integration import ray_height, angular
from sculpt.sequence import complete


class FrontView(View):
    """Use the same perspective division as the head lock and viewer."""

    def render(self, v, t):
        return raster_camera(self.camera,self.camera.project(v),t,*self.z.shape[::-1])


def sensor(view, camera):
    return FrontView(**vars(replace(view,camera=camera)))


def location(view, xyz, *, amount):
    """Fit only the projection on alternating interior blocks, no mesh samples."""
    if (xyz.shape!=view.z.shape+(3,) or not np.isfinite(amount) or not 0<=amount<=1 or
            not np.array_equal(view.camera.R,np.eye(3)) or view.camera.offset[2]):
        raise ValueError("Check front, camera axis and focal fraction")
    core = ndimage.minimum_filter(view.valid,17,mode="constant")
    y,x = np.ogrid[:core.shape[0],:core.shape[1]]
    train = core & ((x//96+y//96)%2==0)
    held = core & ~train
    if not held.any():
        raise ValueError("Missing validation blocks")
    pinhole = fit_lens(xyz,train)
    parallel = fit_lens(xyz,train,perspective=False)
    base = view.camera
    focal = float(np.mean(pinhole[:,0]))
    if np.ptp(pinhole[:,0])>.01*focal:
        raise ValueError("Cannot approximate these focal lengths with one isotropic camera")
    cam = Portrait(base.R,base.scale,base.offset,pinhole[:,1],amount*base.scale/focal)
    evidence = dict(factor=amount,focal=round(focal,5),training=int(train.sum()),held=int(held.sum()),
                    lens=pinhole.round(5).tolist(),parallel=parallel.round(5).tolist(),
                    pinholePx=residual_pixels(xyz,pinhole,held),
                    parallelPx=residual_pixels(xyz,parallel,held,perspective=False),
                    camera=cam.record())
    return cam,held,evidence


def calibrate(photo, solver, amount):
    v = photo.view
    xyz = fit.combine([solver.data[f"pointmap{i}"] for i in (0,2,1,3)])
    cam,held,info = location(v,fit.resize(xyz,v.z.shape),amount=amount)
    # Test the local consequence on untouched repeat depths. A centred
    # derivative is only a field diagnostic. The GLB check uses triangles.
    repeat = repeated_depth(solver,v)
    dz,dx = np.gradient(repeat.astype(float)*cam.scale)
    actual = unit(np.dstack([-dx,dz,np.ones_like(repeat)]))
    n = v.normal
    y,x = np.ogrid[:len(held),:held.shape[1]]
    directions = n.astype(float)
    factor = 1.-cam.inverse_distance*repeat
    directions[...,2] += ((y-cam.center[1])*n[...,1]-(x-cam.center[0])*n[...,0])*(
        cam.inverse_distance/cam.scale)
    directions[...,:2] *= factor[...,None]
    info["slopes"] = {}
    for part,select in (("all",held),("head",held&(y<350)),("feet",held&(y>=1800)),
                        ("toes",held&(y>=1900)),("hands",held&(y>550)&(y<1020)&((x<240)|(x>1124))),
                        ("trunk",held&(y>370)&(y<1770)&(x>400)&(x<950))):
        def median(field):
            return round(float(np.median(angle(field[select],actual[select]))),4)
        info["slopes"][part] = dict(count=int(select.sum()),parallel=median(n),candidate=median(directions))
    return replace(photo,view=sensor(v,cam)),info


def anchor(cache, source, camera, solver, token, pins):
    """Solve the body in the original head chart with logarithmic ray heights."""
    v = source.view
    normal,saturated = ray_height.slopes(camera,v.normal,v.z.shape)
    single = ray_height.encode(camera,np.where(v.valid,v.z,0.).astype(float)).astype("f")
    work = replace(v,normal=normal,z=single)
    def stage(path):
        repeated = repeated_depth(solver,v)
        z = ray_height.encode(camera,np.where(v.valid,repeated,0.).astype(float)).astype("f")
        z = (z+.5*registration_bias(single,z,v.valid)).astype("f")
        initial,n = complete(replace(work,z=z))
        q,costs = angular.fit(initial,n,v.foreground,v.valid,camera.scale,original=single,gain=22.,passes=8)
        np.save(path/"range.npy",q,allow_pickle=False)
        return dict(costs=costs,grazing=int((saturated&v.valid).sum()))
    code = dependencies()
    for path in (Path(__file__),Path(ray_height.__file__),HERE/"h3_front_bias.py"):
        code[path.name] = digest(path)
    path,stats = cache.stage("Pinhole range",dict(code=code,camera=camera.record(),
                              source=pins,samples=token,chart=v.record()),stage)
    return work,np.load(path/"range.npy",allow_pickle=False),dict(key=path.name,stats=stats)
