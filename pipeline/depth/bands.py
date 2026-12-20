"""One source-space correction for absolute and high-pass range errors.

Raw observations stay immutable. Filter the residual in the source camera.
At a mask boundary the normalised Gaussian is not self-adjoint. Its adjoint
is needed to distribute an error to every hit that influenced its mean.
"""
from dataclasses import replace
import cv2
import numpy as np
from .rays import face_geometry


def linearize(error, support, weight, tolerance, bands):
    """Gradient and a positive diagonal upper bound in range coordinates.

    Arrays error and weight contain only the selected pixels, in row-major
    order. Bands are pairs of (sigma in pixels, tolerance in model units).
    For B the row-normalised nonnegative blur and diagonal W, Jensen gives
    (I-B)' W (I-B) <= 2 diag(w + B' w) in quadratic-form order. Use this
    majorizer for each Cauchy reweighting, retaining a direct range term.
    """
    count = int(support.sum())
    if (not count or support.dtype != bool or support.ndim != 2 or error.shape != (count,)
            or weight.shape != (count,) or np.any(weight < 0)
            or not np.isfinite(weight).all() or not np.isfinite(error).all()
            or not np.isfinite(tolerance) or tolerance <= 0):
        raise ValueError('Expected finite range samples and physical precision')
    total = weight / (1. + (error/tolerance)**2)
    gradient = total * error
    image = np.zeros(support.shape,dtype=error.dtype)
    image[support] = error
    mask = support.astype(image.dtype)
    for sigma, limit in bands:
        if not (np.isfinite(limit) and limit > 0 and np.isfinite(sigma) and sigma > 0):
            raise ValueError('Expected positive sampling radius and precision')

        def blur(data):
            return cv2.GaussianBlur(data, (0,0), sigma, borderType=cv2.BORDER_CONSTANT)

        norm = blur(mask)[support]
        high = error - blur(image)[support]/norm
        w = (tolerance/limit)**2 * weight / (1. + (high/limit)**2)
        tmp = np.zeros_like(image)
        # On the reverse pass normalization comes *before* convolution.
        tmp[support] = w * high / norm
        gradient += w * high - blur(tmp)[support]
        tmp[support] = w / norm
        total += 2. * (w + blur(tmp)[support])
    return gradient, total


def equations(vertices, triangles, views, tolerance, bands, *, occluder=None, grazing=.18):
    """Equivalent plane rows for fusion.increment with unmodified normal data.

    Use a capped inverse cosine for the plane conversion near tangency. The
    range fit sees only a Gauss-Newton trial target. Never report scores on
    these synthetic equations. Keep the slope term separate, including its
    visibility and confidence.
    """
    if not np.isfinite(grazing) or not 0 < grazing <= 1:
        raise ValueError('Invalid incidence bound')
    normals = face_geometry(vertices, triangles)[0]
    for view in views:
        hit, _, rendered = view.render(vertices, triangles)
        visible = view.valid & (hit >= 0)
        if occluder is not None:
            other, _, depth = view.render(*occluder)
            visible &= ~((other >= 0) & (depth > rendered))
        cosine = (normals @ view.camera.R[2])[hit[visible]]
        weight = cosine**2
        for confidence in (view.confidence,view.range_confidence):
            if confidence is not None:
                weight *= confidence[visible]
        errors = view.z[visible]-rendered[visible]
        gradient, curvature = linearize(errors,visible,weight,tolerance,
            [(radius*view.camera.scale,limit) for radius,limit in bands])
        target = rendered.copy()
        target[visible] += np.divide(gradient,curvature,out=np.zeros_like(gradient),where=curvature>0.)
        gain = np.zeros_like(rendered)
        gain[visible] = curvature/np.maximum(cosine**2,grazing**2)
        normalizer = max(1.,float(gain.max()))
        yield replace(view,weight=view.weight*normalizer,z=target,confidence=gain/normalizer,
                      range_confidence=None,normal=None)
        if view.normal is not None:
            yield replace(view,name=view.name+' slope',range_confidence=np.zeros_like(rendered))

def keep_hits(original, trial, triangles, cameras, *, passes=4):
    """Hold geometry, never discard a ray. Inputs are in export precision.

    Repeatedly restore entire original triangles supporting a newly lost
    sample. Restoring a triangle can uncover a neighbour. Test every camera
    again and reject the entire step if a loss remains. Cameras is a factory
    so that large native observation sets can be streamed.
    """
    if trial.shape != original.shape or passes < 1:
        raise ValueError('Different mesh or invalid pass count')
    result = trial.copy()
    history = []
    for _ in range(passes):
        hold = np.zeros(len(original),bool)
        lost = {}
        for view in cameras():
            if view.name in lost:
                raise ValueError('Duplicate camera')
            a = view.render(original,triangles)[0]
            b = view.render(result,triangles)[0]
            dropped = view.valid & (a>=0) & (b<0)
            lost[view.name] = int(dropped.sum())
            hold[triangles[a[dropped]].ravel()] = True
        if not lost:
            raise ValueError('No cameras')
        history.append(dict(lost=lost,heldVertices=int(hold.sum())))
        if not hold.any():
            return result, history
        result[hold] = original[hold]
    history.append(dict(rejected=True))
    return original.copy(), history

