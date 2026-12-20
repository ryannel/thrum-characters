"""Calibrate relative range with silhouettes of a rigid opaque subject.

One source, one positive affine distance conversion. The witnesses supply
just a rigid orthographic camera and a mask. No mesh or correspondence is
needed. The method is a diagnostic on complete fields of view. If the
cameras, masks or relative ranges are wrong the estimate can be biased.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize_scalar


@dataclass(frozen=True)
class Strips:
    source: str
    witness: str
    pitch: float
    sine: float
    first: int
    # q coordinates of source pixels at camera depth zero and range codes.
    bin: np.ndarray
    zero: np.ndarray
    code: np.ndarray
    # One row per epipolar strip, including missing and cropped support.
    target: np.ndarray
    foreground: np.ndarray
    available: np.ndarray
    cropped: np.ndarray
    extent: float

    @property
    def common(self):
        return self.available & np.isfinite(self.target)

    @property
    def usable(self):
        return self.common & ~self.cropped

    def residual(self, scale, bias):
        """Predicted minus observed in world units. NaN marks a missing strip."""
        if not (np.isfinite(scale) and scale>=0 and np.isfinite(bias)):
            raise ValueError('Expected finite calibration with nonnegative scale')
        high = np.full(len(self.target),-np.inf)
        np.maximum.at(high,self.bin,self.zero+(self.sine*scale)*self.code)
        result = np.full(len(high),np.nan)
        ok = self.common
        result[ok] = high[ok]+self.sine*bias-self.target[ok]
        return result


def _border(mask):
    result = np.zeros_like(mask)
    result[[0,-1]] = mask[[0,-1]]
    result[:,[0,-1]] = mask[:,[0,-1]]
    return result


def strips(source, name, camera, mask):
    """Build strip maxima without resampling any pixel or using peer depth.

    t is orthogonal to both ray directions. The in-plane axis q points
    towards the source camera. Moving towards its observer holds t fixed
    and increases q. Consequently the highest q point of every complete
    strip must be a first hit of the source as well as an outline in the
    witness. For discrete images use centres on both grids.
    """
    if mask.ndim!=2 or mask.dtype!=bool or not mask.any():
        raise ValueError('Expected a nonempty witness mask')
    a,b = source.camera.R[2],camera.R[2]
    t = np.cross(b,a)
    sine = float(np.linalg.norm(t))
    if sine<np.sqrt(np.finfo(float).eps):
        raise ValueError('Parallel cameras do not constrain range')
    t /= sine
    q = np.cross(t,b)
    width = 2./min(source.camera.scale,camera.scale)

    def coordinates(cam,selected,heights=False):
        y,x = np.nonzero(selected)
        u = (x-cam.offset[0])/cam.scale
        v = (cam.offset[1]-y)/cam.scale
        def component(direction):
            r = cam.R @ direction
            return r[0]*u+r[1]*v-r[2]*cam.offset[2]
        # Nearest strip centre with a consistent rule for exact half ties.
        k = component(t)/width
        index = np.floor(k+.5+np.finfo(float).eps*32*np.maximum(1.,abs(k))).astype(np.int64)
        return (index,component(q)) if heights else index

    fg = source.foreground if source.foreground is not None else source.valid
    all_bins = coordinates(source.camera,fg)
    other_bins,observed = coordinates(camera,mask,True)
    lo = int(min(all_bins.min(),other_bins.min()))
    hi = int(max(all_bins.max(),other_bins.max()))
    if max(all_bins.min(),other_bins.min())>min(all_bins.max(),other_bins.max()):
        raise ValueError('Camera fields do not overlap')
    n = hi+1-lo
    occupied = np.zeros(n,bool)
    occupied[all_bins-lo] = True
    crop = np.zeros(n,bool)
    for cam,foreground in ((source.camera,fg),(camera,mask)):
        crop[coordinates(cam,_border(foreground))-lo] = True
    target = np.full(n,-np.inf)
    np.maximum.at(target,other_bins-lo,observed)
    extent = float(np.ptp(observed))
    bins,zero = coordinates(source.camera,source.valid,True)
    bins -= lo
    present = np.zeros(n,bool)
    present[bins] = True
    return Strips(source.name,name,width,sine,lo,bins,zero,source.z[source.valid].astype(float),
                  target,occupied,present,crop,extent)


def _lines(rows):
    """Keep the exact upper envelope for all nonnegative slopes.

    Within a strip, a pixel whose code AND intercept are no larger than
    another pixel's cannot raise the maximum for any nonnegative scale.
    """
    ok = rows.usable
    if not ok.any():
        raise ValueError('No common uncropped strips for '+rows.witness)
    use = ok[rows.bin]
    k,z,c = rows.bin[use],rows.code[use],rows.zero[use]
    order = np.lexsort((-c,-z,k))
    k,z,c = k[order],z[order],c[order]
    starts = np.r_[0,np.flatnonzero(k[1:]!=k[:-1])+1]
    retain = np.ones(len(z),bool)
    for a,b in zip(starts,np.r_[starts[1:],len(k)],strict=True):
        retain[a+1:b] = c[a+1:b]>np.maximum.accumulate(c[a:b-1])
    ids = k[retain]
    begin = np.r_[0,np.flatnonzero(ids[1:]!=ids[:-1])+1]
    assert np.array_equal(ids[begin],np.flatnonzero(ok))
    return begin,c[retain],z[retain]*rows.sine,rows.target[ok]


def fit(witnesses, *, intervals=128):
    """Profile equal-witness L1 error over a single scale and intercept.

    At fixed slope, each row supplies an intercept with a weight equal to
    its projected parallax divided by the number of rows for its witness.
    Solve the conditional median exactly. Search a uniform scale grid and
    refine each sampled minimum. No global optimum is assumed. Bound the
    search with the spread of the row maxima and the loss at slope zero.
    Report endpoint optima explicitly, never assign a positive slope to a
    constant image or a zero-slope optimum.
    """
    rows = tuple(witnesses)
    if (not rows or len(set(r.witness for r in rows))!=len(rows)
            or len(set(r.source for r in rows))!=1 or not isinstance(intervals,int) or intervals<4):
        raise ValueError('Expected one source and distinct witnesses')
    low = float(rows[0].code.min())
    span = float(rows[0].code.max()-low)
    if span<=0:
        raise ValueError('Constant range codes cannot identify a slope')
    if any(not np.array_equal(r.code,rows[0].code) for r in rows):
        raise ValueError('Different source depth fields')
    bound = max((np.ptp(r.zero)+r.extent)/(r.sine*span) for r in rows)
    if not np.isfinite(bound) or bound<=0:
        raise ValueError('Unobservable image extent')
    groups = [_lines(r) for r in rows]
    factors = np.concatenate([np.full(len(g[0]),r.sine) for r,g in zip(rows,groups,strict=True)])
    weight = np.concatenate([np.full(len(g[0]),r.sine/(len(g[0])*len(rows)))
                             for r,g in zip(rows,groups,strict=True)])
    half = .5*weight.sum()

    def center(offsets):
        order = np.argsort(offsets)
        total = np.cumsum(weight[order])
        i = int(np.searchsorted(total,half))
        bias = offsets[order[i]]
        if i+1<len(total) and abs(total[i]-half)<len(total)*np.finfo(float).eps*half:
            bias = .5*(bias+offsets[order[i+1]])
        return float(bias)

    def evaluate(scale):
        offsets = np.concatenate([target-np.maximum.reduceat(c+scale*z,start)
                                  for start,c,z,target in groups])/factors
        bias = center(offsets)
        return float(weight@abs(offsets-bias)),bias

    # Each row's required bias lies in [lo-k*d, hi-k*d]. Here d is its
    # largest range code and hi uses the best intercept at that code.
    # Therefore F(k) >= k * min_x sum(w |d-x|) - max sum(w |offset+k*d-y|)
    # for any common y. Use the midpoint median for y and the worst endpoint
    # in each row. This remains a bound for a robust fit even if exact
    # projection of the most extreme foreground code is impossible.
    d = np.concatenate([z[start] for start,c,z,target in groups])/factors
    lo = np.concatenate([target-np.maximum.reduceat(c,start)
                         for start,c,z,target in groups])/factors
    hi = np.concatenate([target-c[start] for start,c,z,target in groups])/factors
    middle = center(.5*(lo+hi))
    spread = float(weight@abs(d-center(d)))
    envelope = float(weight@np.maximum(abs(hi-middle),abs(lo-middle)))
    if spread>np.finfo(float).eps*span*weight.sum():
        limit = (evaluate(0.)[0]+envelope)/spread
    else:
        # Once the last competing line drops out, the row slopes are
        # identical and a change of slope is just a change of intercept.
        limit = 0.
        for start,c,z,_ in groups:
            ids = np.repeat(start,np.diff(np.r_[start,len(c)]))
            dz = z[ids]-z
            crossing = np.divide(c-c[ids],dz,out=np.zeros_like(c),where=dz>0)
            limit = max(limit,float(crossing.max()))
    if not limit>0:
        limit = float(bound)

    scales = np.linspace(0.,limit,intervals+1)
    cost = np.array([evaluate(x)[0] for x in scales])
    points = [0.,limit]
    for i,value in enumerate(cost):
        if (i and value>cost[i-1]) or (i<intervals and value>cost[i+1]):
            continue
        if 0<i<intervals and value==cost[i-1]==cost[i+1]:
            continue
        a,b = scales[max(0,i-1)],scales[min(intervals,i+1)]
        opt = minimize_scalar(lambda x:evaluate(x)[0],bounds=(a,b),method='bounded',
                              options=dict(xatol=limit*1.e-12))
        points.extend((float(scales[i]),float(opt.x)))
    best = min(points,key=lambda x:evaluate(x)[0])
    loss,intercept = evaluate(best)
    spacing = float(np.median([r.pitch for r in rows])*.5)
    near = scales[cost<=loss+spacing]
    # The span on the sampled profile is a sensitivity diagnostic, not a
    # confidence interval and not a promise of identifiability.
    return dict(scale=best,bias=intercept,loss=loss,zeroLoss=float(cost[0]),maxScale=limit,
                extentLimit=float(bound),asymptoticSpread=spread,envelope=envelope,
                endpoint=best in (0.,limit),medianPitch=spacing,
                withinPitch=[min(best,float(near.min(initial=best))),
                             max(best,float(near.max(initial=best)))],
                profile=dict(scale=scales.tolist(),loss=cost.tolist()),
                strips={r.witness:int(r.usable.sum()) for r in rows})
