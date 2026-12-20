"""Fixed-ray scorecards. Selection masks and tolerance belong to the capture."""
import cv2
import numpy as np
from .rays import smooth_image


def patches(mask):
    """Eight-connected components. Never combine opposite error signs."""
    count, _, sizes, _ = cv2.connectedComponentsWithStats(mask.astype('uint8'), connectivity=8)
    if count <= 1:
        return dict(count=0, largest=0, box=None)
    x, y, w, h, area = sizes[1+np.argmax(sizes[1:, -1])]
    return dict(count=int(count-1), largest=int(area), box=[int(x), int(y), int(w), int(h)])


def summarize(error, domain, tolerance, *, components=True, origin=(0,0)):
    """Non-finite errors are failures. Null quantiles mean missing rays in that tail."""
    if not np.isfinite(tolerance) or tolerance <= 0 or domain.dtype != bool or error.shape!=domain.shape:
        raise ValueError('Expected source mask and positive tolerance')
    count = int(domain.sum())
    if not count:
        return dict(valid=0, passed=False, reason='no source support')
    vals = error[domain]
    present = np.isfinite(vals)
    n = int(present.sum())
    data = np.abs(vals[present])
    k = int(np.count_nonzero(data <= tolerance))

    def quantile(p):
        index = int(np.ceil(count*p))-1
        return float(np.partition(data, index)[index]) if index < n else None

    stats = dict(valid=count, covered=n, missing=count-n, coverage=n/count,
                 tolerance=float(tolerance), within=k/count, agreeing=k, median=quantile(.5),
                 p95=quantile(.95), worstObserved=float(data.max()) if n else None,
                 signedMedianObserved=float(np.median(vals[present])) if n else None,
                 coveredP95=float(np.percentile(data, 95)) if n else None, passed=k==count)
    if components:
        y, x = np.flatnonzero(domain.any(1)),np.flatnonzero(domain.any(0))
        top, left = int(y.min()), int(x.min())
        crop = np.s_[top:y.max()+1, left:x.max()+1]
        sub, valid = error[crop], domain[crop]
        for label, mask in [('near', sub > tolerance), ('far', sub < -tolerance),
                            ('holes', ~np.isfinite(sub))]:
            comp = patches(mask & valid)
            if comp['box']:
                comp['box'][0] += left+int(origin[0])
                comp['box'][1] += top+int(origin[1])
            stats[label] = comp
    return stats


def residual(view, hit, rendered):
    out = np.full(view.z.shape, np.nan, np.float32)
    ok = view.valid & (hit >= 0)
    out[ok] = rendered[ok]-view.z[ok]
    return out


def relief(error, valid, sigma):
    """Subtract identical neighbourhoods. Missing target neighbours propagate."""
    ok = valid & np.isfinite(error)
    avg = smooth_image(error, ok, sigma)
    fine = error-avg
    # Reject the neighbourhood affected by a lost visible sample as well.
    if np.any(valid & ~ok):
        missing = (valid & ~ok).astype('uint8')
        r = int(np.ceil(sigma*3))
        affected = cv2.dilate(missing, np.ones((2*r+1, 2*r+1), 'uint8'))
        fine[affected > 0] = np.nan
    return fine


def evaluate(view, hit, rendered, tolerance, *, bands=(), regions=None):
    """Evaluate every native sample. A region never substitutes for the full frame."""
    error = residual(view, hit, rendered)
    result = dict(depth=summarize(error, view.valid, tolerance))
    fields = {'depth': error}
    for name, radius, tol in bands:
        fields[name] = relief(error, view.valid, radius*view.camera.scale)
        result[name] = summarize(fields[name], view.valid, tol)
    if regions is not None:
        result['regions'] = {key: {k: summarize(v, mask & view.valid, result[k]['tolerance'])
                                   for k, v in fields.items()} for key, mask in regions.items()}
    result['passed'] = all(result[k]['passed'] for k in fields)
    return result, fields


def all_pass(results, required):
    """No mean over cameras, no substitution for an unobserved one."""
    return bool(required) and all(results.get(key, {}).get('passed') is True for key in required)
