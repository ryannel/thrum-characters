"""One front, one open sheet, fixed projection and untouched test fields."""
from dataclasses import replace
import numpy as np

from h3_front_observe import front
from h3_cameras import working_view
from h3_colour import exclude
from depth.integration.screened import integrate
from sculpt.sequence import as_surface, complete, stamp
from sculpt.surface import Surface

TRIALS = dict(
    literal=("Exact depth", "Pass a triangle through every supplied depth value. Inspect the resulting ridges."),
    head=("Head solver", "The head study’s rectangular range integration with a 9 mm screen."),
    balanced=("Balanced", "Fit gradients only between measured neighbours. Keep depth anchors in each connected region."),
    direction=("Normal priority", "Longer-range integration follows normals more closely. Check the depth cost."),
)


def estimate(photo, method):
    v = photo.view
    if method=="literal":
        return v
    if method=="head":
        return working_view(photo,.009,mute=False)
    if method not in ("balanced","direction"):
        raise ValueError("Unknown front recipe")
    options = dict(length=.020) if method=="balanced" else dict(length=.040,exponent=-1.4)
    z = integrate(v.z,v.normal,v.valid,v.camera.scale,passes=4,**options)
    return replace(v,z=z)


def sculpt(photo, method):
    v = photo.view
    field = estimate(photo,method)
    (q,faces,code),_ = stamp(field,rim=True)
    mesh = as_surface(v.camera,(q,faces,code))
    support = np.zeros(len(mesh.xyz),np.float32)
    count = int(v.foreground.sum())
    support[:count] = (v.valid & ~exclude(photo.rgb))[v.foreground]
    return field, mesh, support


def projection(view, mesh, target):
    """The range target is frozen before triangulation. Check each pixel on reload."""
    if (not np.array_equal(view.foreground,target.foreground)
            or not np.array_equal(view.valid,target.valid)
            or view.camera.record()!=target.camera.record()):
        raise ValueError("The original domain and camera must remain fixed")
    h,_,z = view.render(mesh.xyz,mesh.faces)
    hit = h>=0
    if not np.array_equal(hit,view.foreground):
        raise ValueError("Changed front silhouette")
    zv,_ = complete(target)
    if not np.array_equal(z[hit],zv[hit]):
        raise ValueError("The GLB lost range samples")
    return dict(front=int(hit.sum()),background=int((~hit).sum()),valid=int(view.valid.sum()),
                inferred=int((hit&~view.valid).sum()))
