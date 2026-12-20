"""Calibrate additional pigment cameras against an existing, frozen head.

A vertical shot often hides the entire face. Select a basin using the outer
contour first, including the ear silhouettes. Allow landmark evidence if
it exists, with bounded influence. Never transfer pose labels to the mesh.
"""
import json

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from banana import sha
from capture_light import landmarks
from turnaround.albedo import audit_pixels
from .bundle import lookup
from .observations import DENSE, Panel, checked, component, shrink
from .project import Camera, correspondences, outline


def verified(sheet, reference, *, allow_diagnostics=False):
    """Check all ten cells even if only two will contribute. Read original pixels."""
    checked(reference/'front.png',reference/'concept.png')
    image,=[sheet/f for f in ('sheet.jpg','sheet.png') if (sheet/f).is_file()]
    review=json.loads((sheet/'review.json').read_text())
    receipt=json.loads((sheet/'sheet.json').read_text())
    submitted=json.loads((sheet/'sheet-submission.json').read_text())
    if any(receipt[k]!=submitted[k] for k in ('inputs','prompt','config')):
        raise ValueError('Different submission and receipt')
    ref=reference/'front.png'
    if 'balanced.png' in receipt['inputs']:
        from turnaround.illumination import checked_conditioning
        ref=checked_conditioning(sheet/'balanced.png',reference)
    digest=checked(image,ref)
    cells=review['cells']
    if (digest!=review['sha256'] or len(cells)!=len(DENSE)
            or receipt['prompt']!=(sheet.parent/'prompt.txt').read_text().strip()):
        raise ValueError('Capture review or prompt mismatch')
    with Image.open(image) as im:
        if list(im.size)!=review['size'] or receipt['size']!=review['size']:
            raise ValueError('Invalid sheet size')
        for k,r in enumerate(cells,1):
            l,t,u,b=r['crop']
            # A cropped neck at the lower image edge is routine. Check
            # the cranium itself against the decoded silhouette in panel().
            if (r['index']!=k or r['heads']!=1
                    or not (0<=l<u<=im.width and 0<=t<b<=im.height)):
                raise ValueError('Check separation for view '+str(k))
            if r['light']['flags'] and not allow_diagnostics:
                raise ValueError('Lighting review failed for view '+str(k))
        if not allow_diagnostics and audit_pixels(im,review)['flags']:
            raise ValueError('Current colour or separation check failed')
    return image,review


def panel(name,full):
    im=shrink(full)
    o=Panel(name,im,component(im.min(2)<220))
    if o.top<=1 or o.lo[o.rows].min()<=1 or o.hi[o.rows].max()>=o.w-2:
        raise ValueError('Incomplete silhouette')
    marks=np.asarray(landmarks(full)) if name in ('above','below','front','left45','right45') else None
    o.points=(marks+.5)*.25-.5 if marks is not None and marks.shape==(478,2) else None
    return o


def start_pose(o,v,pitch):
    """Match the maximum breadth at the skull, excluding the shoulders."""
    site=Camera(0.,0.,1.,0.,pitch).project(v[v[:,1]>-93.])
    xmin,xmax=site[:,0].min(),site[:,0].max()
    # Both ears may be lower than the eyes in an underside shot.
    rows=o.rows[o.rows<o.top+.84*o.height]
    lo,hi=o.lo[rows].min(),o.hi[rows].max()
    scale=(hi-lo)/(xmax-xmin)
    return np.array([.5*(lo+hi-scale*(xmin+xmax)),o.top-scale*site[:,1].min(),scale,0.,pitch,0.])


def contour(o,v,t,camera,span):
    xy,points,*_=outline(o,v,t,camera)
    # The seam and the neck cut can be visible through the bottom of
    # a neck. Neither is a measured edge of the photographed head.
    keep=(points[:,1]>-1.54*span)&(xy[:,1]<o.bottom-5)
    if camera.pitch<0:
        # A low camera can see the tip of a long chin below the usual
        # neck cutoff. Keep this front edge in the angle comparison.
        front=(points[:,2]>-.45*span)&(xy[:,1]<o.bottom-5)
        keep=front|(keep&((abs(points[:,0])>.80*span)|(points[:,1]>-.75*span)))
    if o.name in ('above','below'):
        # A long neck can project past the lower middle of the skull
        # in either direction. A raster of the face alone would count
        # an internal seam there as an observed silhouette mismatch.
        keep&=(xy[:,1]<o.top+.60*o.height)|(abs(points[:,0])>.82*span)
    return points[keep][::2]


def pitch_flags(pitch):
    """Report a shallow supplemental camera without forcing its elevation."""
    return ['shallow supplemental view'] if abs(pitch)<35. else []


def fit(o,v,t,span,body=None,*,candidates_out=None):
    if o.name not in ('above','below'):
        raise ValueError('Expected a superior or inferior view')
    sign=1 if o.name=='above' else -1
    marks=None
    if body is not None and o.points is not None:
        marks=correspondences(body,o.points)
    # A one-way distance can favour a partial match which projects only
    # onto the ears. Require support for the observed upper arc too. The
    # lower part may contain the photographer's neck cut or shoulders.
    contours,_=cv2.findContours(o.mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    border=max(contours,key=cv2.contourArea)[:,0]
    observed=border[border[:,1]<o.top+.54*o.height][::2]

    def evaluate(q,edge):
        cam=Camera(*q)
        xy=cam.project(edge)
        error=(lookup(o.sdf,xy)-.8)/cam.scale
        d=None if marks is None else (cam.project(marks[0])[:,:2]-marks[1])/cam.scale
        return error,d

    def residual(q,edge):
        error,d=evaluate(q,edge)
        # Angles are weak priors to disambiguate roll and yaw at the poles.
        values=[error, np.array([q[3],q[5]])*.5]
        if d is not None:
            values.append(np.tile(d.ravel(),max(1,round(.33*len(error)/d.size))))
        return np.concatenate(values)

    def score(q,edge):
        error,d=evaluate(q,edge)
        if len(edge)<80:
            return float('inf')
        tree=cKDTree(Camera(*q).project(edge)[:,:2])
        reverse=tree.query(observed)[0]/q[2]
        # Saturate large deviations. The silhouette can include shoulders
        # on one side, especially when looking down past the ears.
        def robust(values):
            return np.mean(np.arctan(abs(values)/(.05*span))*(.05*span))
        return float(.65*robust(error)+.35*robust(reverse)+
                     (0 if d is None else .33*np.mean(np.minimum(abs(d),.2*span))))

    def optimise(q,steps,limit,refine=False):
        base=q.copy()
        margin=np.array([.18*o.w,.18*o.h,.25*q[2],13.,limit,10.])
        lo,hi=base-margin,base+margin
        lo[4],hi[4]=max(lo[4],min(sign*2,sign*90)),min(hi[4],max(sign*2,sign*90))
        for iteration in range(steps):
            edge=contour(o,v,t,Camera(*q),span)
            if len(edge)<80:
                return None
            scale=.024 if refine and iteration>=2 else .045
            q=least_squares(residual,q,args=(edge,),bounds=(lo,hi),x_scale='jac',
                            loss='cauchy' if refine else 'soft_l1',f_scale=scale*span,max_nfev=18).x
        edge=contour(o,v,t,Camera(*q),span)
        return score(q,edge),q,edge

    candidates=[optimise(start_pose(o,v,sign*a),2,8.) for a in range(6,90,10)]
    ordered=sorted((r for r in candidates if r is not None),key=lambda r:r[0])
    if not ordered:
        raise ValueError('No unoccluded contour')
    results=[optimise(r[1],5,13.,refine=True) for r in ordered[:3]]
    if candidates_out is not None:
        candidates_out.extend((float(score),q.copy()) for score,q,_ in ordered if np.isfinite(score))
        candidates_out.extend((float(r[0]),r[1].copy()) for r in results if r is not None and np.isfinite(r[0]))
    rank,q,edge=min((r for r in results if r is not None),key=lambda r:r[0])
    o.cam=Camera(*q)
    error,d=evaluate(q,edge)
    # Keep the original, stricter absolute error for acceptance. The
    # robust rank is only for comparing hypotheses on the same image.
    best=float(np.mean(np.minimum(abs(error),.2*span))+
               (0 if d is None else .33*np.mean(np.minimum(abs(d),.2*span))))
    # Do not let a near-frontal pose or a poor match replace evidence
    # already available in the horizontal ring.
    issues=pitch_flags(q[4])
    if best>.095*span or np.median(abs(error))>.065*span: issues.append('unreliable contour')
    return dict(camera=q.tolist(),scoreMm=best,rank=rank,points=len(edge),contourMm=float(np.median(abs(error))),
                contourP90Mm=float(np.percentile(abs(error),90)),
                landmarksMm=None if d is None else float(np.median(np.linalg.norm(d,axis=1))),
                basins=[[round(float(r[1][4]),2),round(r[0],3)] for r in ordered],flags=issues)


def register(sheet,reference,parts,origin,span,body,points,offset,*,full_ring=False,ref_roll=0.):
    """Measure colour-only views, retaining the validated sculpt and rig.

    If the original colour was blocked, register an entire independent
    ring. Otherwise leave the original ring in place and add the two
    missing views only. No rigid poses are copied across sheets.
    """
    from base import triangles,normals
    from .anchors import coordinates
    from .bundle import fit_pose,vec
    from .project import calibrate
    from .texture import prepare_panel
    image,review=verified(sheet,reference)
    v=np.float32((parts[0].v-origin)*100.)
    t=triangles(parts[0].f)
    n=normals(v,t)
    report=dict(sheet=review['sha256'],review=sha(sheet/'review.json'),views={},
                inputs=json.loads((sheet/'sheet.json').read_text())['inputs'])
    result={}
    with Image.open(image) as im:
        for key,row in zip(DENSE,review['cells'],strict=True):
            steep=key in ('above','below')
            if not steep and not full_ring:
                continue
            tile=np.array(im.crop(row['crop']).convert('RGB'))
            o=panel(key,tile)
            if steep:
                check=fit(o,v,t,span,body)
                report['views'][key]=check
                if check['flags']:
                    continue
                o.pole=key
            elif key=='front':
                if o.points is None:
                    raise ValueError('Missing frontal features on supplementary sheet')
                _,mid,px=coordinates(o.points,span)
                o.cam=Camera(*mid,px,0.,0.)
            else:
                o.cam=calibrate(o,v,t,body)
                o.refine_pose=True
                fit_pose(o,body,v,t,n,span,vec(o.cam),steps=5)
                edge=contour(o,v,t,o.cam,span)
                err=np.abs(lookup(o.sdf,o.cam.project(edge))-.8)/o.cam.scale
                if len(edge)<80 or np.median(err)>.095*span:
                    raise ValueError('Unreliable colour contour for '+key)
                report['views'][key]=dict(camera=o.cam.as_array().tolist(),
                                         contourMm=float(np.median(err)))
            report['views'].setdefault(key,dict(camera=o.cam.as_array().tolist()))
            prepare_panel(o,tile,parts,origin,points,span,offset,ref_roll=ref_roll)
            result[key if full_ring else 'extra_'+key]=o
    if not result:
        raise ValueError('No reliable supplemental cameras')
    return result,report
