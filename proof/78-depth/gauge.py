"""Falsify the explanation that the fixed scale and offset alone cause disagreement.

No fitted shape. No warps. Use necessary epipolar constraints of *other*
silhouettes. Give the candidate an arbitrary non-negative scale, an arbitrary
offset, and even all the empty space between disconnected silhouette intervals.
This is a diagnostic conditional on the rigid poses and complete framing in
the tested strips. Never feed an alternate calibration back to a score.
"""
from dataclasses import replace
import sys
import cv2
import numpy as np
from scipy.ndimage import maximum_filter1d,minimum_filter1d
from scipy.optimize import linprog
from PIL import Image
from common import HERE,read,sha,save
from clay.observations import component,DENSE
from fields import native
from data import paths,depth_file
from depth.rays import interior,digest
from multifit import depth_axis
from turnaround.capture import plate
from turnaround.fields import measurement

MARGIN = np.sqrt(2.)+1.  # two half diagonals plus a pixel for antialiasing


def strip(source,peer,outline,x,y):
    """Enclose all depths that can put a ray inside a peer silhouette.

    Column zero is the projection onto the epipolar line, in peer pixels.
    The second coordinate is constant as depth moves along the source ray.
    Floor bins enlarged on both sides bound all pixel footprint intersections.
    Disregard strips which touch a cropped foreground border.
    """
    s,p = source.camera,peer.camera
    direction = (p.R[:2]@s.R[2])*[p.scale,-p.scale]
    gain = np.linalg.norm(direction)
    if gain<=np.finfo(float).eps*p.scale:
        raise ValueError('Parallel cameras do not constrain range by parallax')
    tangent = direction/gain
    normal = tangent[::-1]*[1.,-1.]
    h,w = outline.shape
    origin = int(np.ceil(np.hypot(w,h)))+8
    n = 2*origin
    pad = int(np.ceil(MARGIN))
    def bin_(x,y):
        return np.floor(x*normal[0]+y*normal[1]).astype(int)+origin
    yy,xx = np.where(outline)
    column = xx*tangent[0]+yy*tangent[1]
    row = bin_(xx,yy)
    lo,hi = np.full(n,np.inf),np.full(n,-np.inf)
    np.minimum.at(lo,row,column)
    np.maximum.at(hi,row,column)
    clipped = np.zeros(n,bool)
    clipped[row[(xx<pad)|(xx>=w-pad)|(yy<pad)|(yy>=h-pad)]] = True
    lo = minimum_filter1d(lo,2*pad+1)-MARGIN
    hi = maximum_filter1d(hi,2*pad+1)+MARGIN
    clipped = maximum_filter1d(clipped,2*pad+1)
    # Project (x, y, depth=0) once as an affine function of x,y.
    basis = p.project(s.unproject(np.array([[0,0,0],[1,0,0],[0,1,0]],float)))[:,:2]
    base = basis[0]
    a,b = basis[1:]-base
    u,v = (q+i*x+j*y for q,i,j in zip(base,a,b))
    at = u*tangent[0]+v*tangent[1]
    idx = np.clip(bin_(u,v),0,n-1)
    low = (lo[idx]-at)/gain
    high = (hi[idx]-at)/gain
    return low,high,clipped[idx]


def minimax(z,low,high,tolerance):
    """Minimise worst range excess. A dual witness uses at most three rows."""
    if not len(z) or np.any(low>high) or not np.isfinite([z,low,high]).all():
        raise ValueError('Use nonempty compatible intervals')
    levels,ids = np.unique(z,return_inverse=True)
    lo,hi = np.full(len(levels),-np.inf),np.full(len(levels),np.inf)
    np.maximum.at(lo,ids,low)
    np.minimum.at(hi,ids,high)
    mat = np.column_stack((levels,np.ones(len(levels))))
    bound = np.r_[hi,-lo]
    A = np.column_stack((np.vstack((mat,-mat)),-np.ones(len(bound))))
    result = linprog([0.,0.,1.],A_ub=A,b_ub=bound,bounds=[(0,None),(None,None),(0,None)],method='highs')
    if not result.success:
        raise RuntimeError(result.message)
    gain,bias,radius = result.x
    def failures(d):
        return int(np.sum((d<low-tolerance)|(d>high+tolerance)))
    current = failures(z)
    after = failures(gain*z+bias)
    # The dual bound needs only input rays, no LP solver. Non-negative
    # multipliers cancel the offset. The residual scale term is >=0.
    multipliers = -result.ineqlin.marginals
    dual = -multipliers@bound
    assert np.isclose(dual,radius) and multipliers@A[:,0]>=-1.e-6
    assert abs(multipliers@A[:,1])<1.e-6 and multipliers.sum()<=1.+1.e-6
    witness = []
    for j in np.flatnonzero(multipliers>0):
        k = j%len(levels)
        upper = j<len(levels)
        take = (ids==k)&((high==hi[k]) if upper else (low==lo[k]))
        i = int(take.argmax())
        assert take[i]
        witness.append(dict(index=i,z=float(z[i]),low=float(low[i]),high=float(high[i]),
                            sense='upper' if upper else 'lower',weight=float(multipliers[j])))
    # The minimax optimum can collapse every range to a constant. Find
    # the whole interval of slopes consistent with this necessary test.
    feasible = None
    if radius<=tolerance+1.e-7:
        extremes = []
        for sign in (1.,-1.):
            edge = linprog([sign,0.],A_ub=A[:,:2],b_ub=bound+tolerance,
                           bounds=[(0,None),(None,None)],method='highs')
            if edge.status==3:
                extremes.append(None)
            elif edge.success:
                extremes.append(float(edge.x[0]))
            else:
                raise ValueError(edge.message)
        feasible = extremes
    return dict(pixels=len(z),uniqueLevels=len(levels),originalFailures=current,
                minimaxFailures=after,scale=gain,bias=bias,radiusMm=radius,dualBoundMm=float(dual),
                toleranceMm=tolerance,contradiction=bool(dual>tolerance+1.e-6),
                feasibleSlope=feasible,witness=witness)


def measure(o,z,others,threshold,cut=None):
    y,x = np.where(o.valid)
    low = np.full(len(y),-np.inf)
    high = -low
    peers = []
    clipped = np.zeros(len(y),bool)
    absent = np.zeros(len(y),bool)
    for peer,outline in others:
        lo,hi,crop = strip(o,peer,outline,x,y)
        clipped |= crop
        absent |= lo>hi
        np.maximum(lo,low,out=low)
        np.minimum(hi,high,out=high)
        peers.append(peer.name)
    bad = (~clipped)&(low>high)
    valid = ~bad&~clipped
    dist = cv2.distanceTransform(o.valid.astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    results = dict(peers=peers,total=len(x),touchCropped=int(clipped.sum()),
                   noPeerStrip=int((absent&~clipped).sum()),emptyIntersection=int(bad.sum()))
    inset = valid&(dist[y,x]>threshold*o.camera.scale)
    sets = [('interior',valid),('inset',inset)]
    if cut is not None:
        # A separate sensitivity result excludes the photographed neck
        # termination. Keep the entire original analysis and all exclusions.
        use = inset&(y<cut)
        results['rowLimitPx'] = cut
        sets.append(('upper',use))
    for key,keep in sets:
        mask = np.flatnonzero(keep)
        score = minimax(z[y[mask],x[mask]],low[mask],high[mask],threshold)
        for q in score['witness']:
            i = mask[q.pop('index')]
            q.update(x=int(x[i]),y=int(y[i]),depthInsetPx=float(dist[y[i],x[i]]))
        results[key] = score
    assert results['total']==results['touchCropped']+results['emptyIntersection']+results['interior']['pixels']
    return results


def control():
    from control import ellipsoid,main_views,camera
    v,t = ellipsoid(250,[0,0,0],[69,89,82])
    views = main_views(v,t)
    outlines = [(q,q.render(v,t)[0]>=0) for q in views]
    rows = {}
    tolerance = 2./views[0].camera.scale
    for i,o in enumerate(views):
        peers = [outlines[(i+1)%4],outlines[(i+3)%4]]
        data = measure(o,o.z,peers,tolerance)
        assert not data['emptyIntersection'] and not data['interior']['originalFailures']
        key = o.name
        rows[key] = data
    # A translated label can make the silhouettes themselves incompatible.
    moved = replace(views[0],camera=camera(0,offset=(157.,110.,0.)))
    rows['wrongPose'] = measure(moved,moved.z,[outlines[1],outlines[3]],tolerance)
    assert rows['wrongPose']['emptyIntersection']>0
    z = np.array([3.,4.,5.])
    # Three individually consistent intervals with an incompatible slope change.
    mid = np.array([0.,10.,11.])
    example = minimax(z,mid-1.,mid+1.,1.)
    assert np.isclose(example['radiusMm'],1.25) and example['contradiction']
    rows['incompatible'] = example
    save(HERE/'control/gauge.json',rows)
    print('Four clean views, wrong pose and three-ray counterexample passed',flush=True)


def run(name,cohort):
    _,atlas,fields,cal = paths(name,cohort)
    folder = native(name,cohort)
    reg = read(cal/'cameras.json')
    rec = read(folder/'registration.json')
    assert rec['calibration']==sha(cal/'cameras.json')
    threshold = read(HERE/'tolerances.json')['limits']['depth']['toleranceSpan']*reg['span']
    labels = ['atlasFront' if 'atlasFront' in reg['views'] else 'front','left','rear','right']
    obs = {k:measurement(folder,k,rec) for k in labels}
    boxes = [row['crop'] for row in read(atlas/'review.json')['cells'][::2][:4]]
    masks = {}
    with Image.open(plate(atlas)) as img:
        for key,box in zip(labels,boxes,strict=True):
            c = component(np.asarray(img.crop(box).convert('RGB')).min(2)<220)
            assert digest(interior(c))==rec['views'][key]['source']
            masks[key] = c
    report = dict(cameras=rec['calibration'],marginPx=MARGIN,results={})
    path = depth_file(name,cohort,fields)
    assert sha(path)==reg['inputs']['depth']
    with Image.open(path) as depths:
        for i,k in enumerate(labels):
            o = obs[k]
            spec = reg['views'][k]['calibration']
            raw = depth_axis(np.asarray(depths.crop(boxes[i]).convert('RGB')))
            z = raw.astype(float)*spec['scale']+spec['bias']
            # Verify the exact original float32 decode even where a single
            # pastel background code gives an extremely long outlier ray.
            assert np.array_equal((raw*spec['scale']+spec['bias']).astype('f'),o.z)
            peers = [labels[(i+1)%4],labels[(i+3)%4]]
            limit = float(o.camera.project(np.array([0.,-1.7*reg['span'],-80.]))[1])
            data = measure(o,z,[(obs[j],masks[j]) for j in peers],threshold,limit)
            data['float32MaxDeltaMm'] = float(abs(z[o.valid]-o.z[o.valid]).max())
            for part in ('interior','inset','upper'):
                row = data[part]
                row['rawScale'] = row['scale']*spec['scale']
                row['rawBias'] = row['scale']*spec['bias']+row['bias']
                for w in row['witness']:
                    w['raw'] = float(raw[w['y'],w['x']])
            report['results'][k] = data
            print(name,cohort,k,'no common interval',data['emptyIntersection'],'radius, mm',
                  *[round(data[part]['radiusMm'],4) for part in ('interior','inset')],
                  'upper feasible',data['upper']['feasibleSlope'],flush=True)
    save(HERE/name/(cohort+'-gauge.json'),report)


if __name__=='__main__':
    control()
    for arg in sys.argv[1:]:
        run(*arg.split('/'))
