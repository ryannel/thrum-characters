"""Measure the actual exported surface on fixed, native source rays.

The crop, landmarks, region support, depth coefficients and observation
masks are prepared before opening a candidate. Neck truncation is fixed
by triangle index. Render both the scanned bust and the complete GLB.
"""
from dataclasses import dataclass
import numpy as np
from banana import sha
from base import triangles,catmull,normals,unit
from conform import EAR_EDGE,EAR_ROOT,mirror
from depth.rays import digest
from depth.evaluate import summarize,evaluate,all_pass
from raster import interp
from .registration import head_triangles,MAIN
from .rig import patches
from .verify import Rig


def combined(parts):
    vertices,faces = [],[]
    first = 0
    for v,t in parts:
        vertices.append(v)
        faces.append(t+first)
        first += len(v)
    return np.vstack(vertices),np.vstack(faces)


@dataclass
class Fixture:
    """Once per source pack. All candidates use this exact topology."""
    points: np.ndarray
    rest: np.ndarray
    skin: np.ndarray
    cut: np.ndarray
    span: float
    ears: np.ndarray

    @classmethod
    def load(cls,calibration,record):
        file = calibration/'scaffold.npz'
        if sha(file)!=record['reference']:
            raise ValueError('Different source of region geometry')
        with np.load(file,allow_pickle=False) as data:
            body = data['body']
            ids,q,_ = patches(body)
            S,q = catmull(len(ids),q)
            U,q = catmull(S.shape[0],q)
            v,t = U@(S@body[ids]),triangles(q)
            span = record['span']
            sites = np.r_[EAR_EDGE,EAR_ROOT]
            return cls(data['p'],v,t,head_triangles(v,t,span),span,
                       body[[mirror()[sites],sites]])

    def geometry(self,path):
        rig = Rig(path)
        v,t = rig.parts['Skin']
        if not np.array_equal(t,self.skin) or len(v)!=len(self.rest):
            raise ValueError('Different export topology')
        bust = combined([(v,self.cut),rig.parts['Eyes']])
        return bust,combined(list(rig.parts.values()))

    def regions(self):
        """Fixed, overlapping ROIs in the portrait and HM08 rest frame (mm).

        Include a small rim around the feature to expose misplaced edges.
        Never infer visibility from the candidate. A back view will have
        no frontal support, which is explicitly recorded in its report.
        """
        p = self.points/self.span
        v,t = self.rest,self.cut
        x,y,z = (v[t].mean(1)/self.span).T
        n = normals(v,t)[t].mean(1)
        def between(label):
            a,b = p[list(label)].min(0),p[list(label)].max(0)
            return a,b
        def feature(sites,margin):
            a,b = between(sites)
            return ((x>=a[0]-margin)&(x<=b[0]+margin)&(y>=a[1]-margin)&
                    (y<=b[1]+margin)&(z>-.55))
        center = p[6,0]
        lateral = np.abs(x-center)
        front = (z>-.35)&(lateral<.36)
        medial = front&(lateral<.19)
        low = (y<p[17,1])&(y>p[152,1]-.42)&(z>-1.55)
        def ear(sites):
            # The cranial attachment and helix bound height and width.
            # Include the concha forward of that strip and the entire lobe.
            low,high = sites.min(0)/self.span, sites.max(0)/self.span
            return ((x>low[0]-.08)&(x<high[0]+.12)&(y>low[1]-.22)&(y<high[1]+.22)
                    &(z>low[2]-.16)&(z<high[2]+.40))
        crown = (y>.9)&(n[:,1]>.2)
        return {
            'bridge': medial&(y<p[6,1]+.06)&(y>p[5,1]-.025),
            'tip': medial&(y<p[5,1]+.025)&(y>p[1,1]-.04),
            'wings': front&(lateral>.115)&(y<p[4,1]+.08)&(y>p[2,1]-.055),
            'nostrils': front&(lateral>.045)&(lateral<.245)&(y<p[1,1]+.04)&(y>p[2,1]-.05),
            'lidA':feature((33,133,159,145),.072),
            'lidB':feature((263,362,386,374),.072),
            'lips':feature((61,291,0,13,14,17),.065),
            'earA':ear(self.ears[0]),'earB':ear(self.ears[1]),
            'jaw':low,'underside':low&(n[:,1]<-.25)&(abs(x)<.93),
            'crown':crown,'nape':(z< -1.75)&(y<-.55),
            'forehead':(z>-.67)&(y>.25)&(y<=.9),
            'cheeks':(z>-.75)&(abs(x)>.36)&(abs(x)<.91)&(y<-.16)&(y>-.94),
            'upperNeck':(y<p[152,1]-.15),
        }


def windows(view,fixture,domain):
    """Make visible masks on a frozen scaffold, before reading any export."""
    h,_,_ = view.render(fixture.rest,fixture.cut)
    rows = {}
    on = (h>=0)&domain
    idx = np.maximum(0,h)
    for k,faces in fixture.regions().items():
        mask = faces[idx]&on
        yy,xx = np.flatnonzero(mask.any(1)),np.flatnonzero(mask.any(0))
        if not len(xx):
            rows[k] = None
            continue
        x,y = int(xx[0]),int(yy[0])
        box = np.s_[y:yy[-1]+1,x:xx[-1]+1]
        rows[k] = ((x,y),box,mask[box].copy())
    return rows


def band_spec(limits,span):
    return [(k,r['sigmaSpan']*span,r['toleranceSpan']*span) for k,r in limits.items() if k!='depth']


def angular_error(view,bust,hit,bar):
    """Signed range and normal angle use the same unmodified first hits.

    The normal pass can have its own holes. A zero normal denotes no
    observation. Recompute shading normals on the re-imported triangles.
    """
    v,t = bust
    n = normals(v,t)
    canvas = np.full(hit.shape,np.nan,'f')
    valid = np.any(view.normal!=0,axis=2)
    for y in range(0,len(hit),128):
        band = slice(y,y+128)
        match = (hit[band]>=0)&valid[band]
        predicted = unit(interp(n,t,hit[band][match],bar[band][match]))@view.camera.R.T
        d = np.einsum('ij,ij->i',view.normal[band][match],predicted)
        canvas[band][match] = np.degrees(np.arccos(np.clip(d,-1.,1.)))
    return canvas,valid


def describe_angles(angle,valid):
    values = angle[valid]
    covered = values[np.isfinite(values)]
    def quantile(p):
        index = int(np.ceil(len(values)*p))-1
        return float(np.partition(covered,index)[index]) if 0<=index<len(covered) else None
    return dict(valid=len(values),covered=len(covered),median=quantile(.5),p95=quantile(.95),
                coveredP95=float(np.percentile(covered,95)) if len(covered) else None)


def measure(view,geom,domain,rois,limits,span,*,full=True):
    bust,uncut = geom
    if np.any(view.valid&~domain):
        raise ValueError('Unexpected depth outside the source domain')
    hit,bar,z = view.render(*bust)
    tol = limits['depth']['toleranceSpan']*span
    result,fields = evaluate(view,hit,z,tol,bands=band_spec(limits,span))
    result['regions'] = {}
    result['sourceMissing'] = int((domain&~view.valid).sum())
    result['renderedOutsideInterior'] = int(((hit>=0)&~domain).sum())
    if view.normal is not None:
        angle,measured = angular_error(view,bust,hit,bar)
        result['normalDegrees'] = describe_angles(angle,measured)
        result['normalUnavailable'] = int((domain&~measured).sum())
    del bar
    result['accepted'] = result['passed'] and not result['sourceMissing']
    result['allInterior'] = {k:dict(n=int(domain.sum()),within=result[k]['agreeing']/int(domain.sum()))
                             for k in fields}
    for key,roi in rois.items():
        if roi is None:
            result['regions'][key] = dict(interior=0,reason='no visible reference support')
            continue
        origin,crop,mask = roi
        item = dict(interior=int(mask.sum()),mask=digest(mask),origin=list(origin))
        item['sourceMissing'] = int((mask&~view.valid[crop]).sum())
        if view.normal is not None:
            item['normalDegrees'] = describe_angles(angle[crop],mask&measured[crop])
        for band,field in fields.items():
            item[band] = summarize(field[crop],mask,result[band]['tolerance'],origin=origin)
        result['regions'][key] = item
    if full:
        h,_,actual = view.render(*uncut)
        raw = np.where(h>=0,actual-view.z,np.nan)
        result['fullExport'] = summarize(raw,view.valid,tol)
        result['uncroppedChange'] = int((((h>=0)!=(hit>=0))|((hit>=0)&(abs(actual-z)>.001)))[view.valid].sum())
    return result,fields,hit,z


def certify(results):
    required = ('atlasFront' if 'atlasFront' in results else 'front',*MAIN[1:])
    extra = ('front',) if 'atlasFront' in results else ()
    tests = required+extra
    return dict(required=list(required),additionalFront=list(extra),depthAndRelief=all_pass(results,tests),
                complete=all(results.get(k,{}).get('accepted',False) for k in tests),
                failed=[k for k in tests if not results.get(k,{}).get('accepted',False)])
