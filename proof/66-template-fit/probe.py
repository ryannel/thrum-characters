"""Offline diagnostic only. Fit frontal relief without reading any sculpt or guided scan."""
from pathlib import Path
import json
import hashlib
import sys
import os

import cv2
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'pipeline'))
from base import config, human, ramp
from conform import camera, landmarks, mirror, Fit
from multifit import Observation, Surface, SITES
from raster import read

def anchored(d):
    """Reuse HM08 sites and the recipe, fitting only their frontal XY positions."""
    cfg = config(d.name)
    span = cfg.get('pupilSpanMm', 62.5)
    v = human(cfg)
    front = landmarks(d)
    center, scale = camera(front, span / 100)
    ey, ez = v[[6785, 6828], 1:].mean(0)
    fit = Fit(d, cfg, v.copy(), v, front, center, scale, ey, ez, [], None, None, None, None)
    pairs = SITES + [(747, 152), (mirror()[7191], 61), (mirror()[7086], 98)]
    ids, lm = np.asarray(pairs).T
    site = np.vstack([v[ids], v[[6785, 6828]].mean(0), v[mirror()[[6785, 6828]]].mean(0)])
    move = fit.to_world(front[np.r_[lm, 473, 468]]) - site[:, :2]
    warp = RBFInterpolator(site, move, smoothing=.002)
    weight = ramp(ez-.85, ez-.15, v[:, 2]) * ramp(ey-1.6, ey-1, v[:, 1]) * ramp(.95,.60,abs(v[:,0]))
    fit.v[:, :2] += warp(v)*weight[:, None]
    return fit, span

def outline(vertices, edges, rows):
    """Exact frontmost Z of a piecewise linear mesh at each requested Y."""
    a, b = vertices[edges].transpose(1,0,2)
    lo, hi = np.minimum(a[:,1],b[:,1]), np.maximum(a[:,1],b[:,1])
    ids, alpha = [], []
    for y in rows:
        k = np.flatnonzero((lo <= y) & (hi > y))
        if not len(k):
            raise ValueError('Missing mesh cross-section')
        t = (y-a[k,1])/(b[k,1]-a[k,1])
        i = np.argmax(a[k,2] + t*(b[k,2]-a[k,2]))
        ids.append(k[i])
        alpha.append(t[i])
    return edges[ids], np.asarray(alpha)

def along(data, line):
    (i, j), t = line[0].T, line[1]
    if data.ndim == 2:
        t = t[:,None]
    return data[i]*(1-t) + data[j]*t

def sheet(d, side, rows, span):
    # All panels share a canvas. Use its frontal eye line and pupil scale.
    p = landmarks(d, 'face')
    center, px = camera(p, span)
    im = read(d / (side + '.jpg'))
    if im.shape[0] != read(d/'face.jpg').shape[0]:
        raise ValueError('Different panel scales')
    if side == 'west':
        im = im[:,::-1]
    mask = (im.min(2) < 217).astype('uint8')
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    m = labels == (1 + stats[1:,4].argmax())
    ys = np.flatnonzero(m.any(1))
    zs = (m.shape[1]-1-np.argmax(m[ys,::-1],1)) / px
    return np.interp(rows, (ys-center[1])/px, gaussian_filter1d(zs, px*.5), left=np.nan, right=np.nan)

def relief(fit, span):
    """Use production visibility, normal sign calibration and robust depth weights.
    Solve for smooth forward/backward displacements on the original topology.
    """
    s = Surface(fit)
    obs = Observation(fit,'front')
    xyz = (s.base - [0,fit.eye_y,fit.eye_z])*100.
    # Gaussian basis with spacing proportional to IPD. Preserve the back of the head.
    centers = np.mgrid[-.8:.81:.2, -1.8:1.01:.2].reshape(2,-1).T
    dist = xyz[:,None,:2]/span - centers
    basis = np.exp(-.5*np.sum(dist**2,axis=2)/.2**2)
    basis /= np.maximum(basis.sum(1, keepdims=True),1e-8)
    basis *= (ramp(-1.3,-.55,xyz[:,2]/span)*ramp(1.2,.8,abs(xyz[:,0])/span)
              *ramp(-2.2,-1.7,xyz[:,1]/span)*ramp(1.6,1.,xyz[:,1]/span))[:,None]
    # Replace the normal-offset degree of freedom with a Z-only one.
    zero = s.stencil * 0
    s.M = [zero,zero,s.stencil]
    obs.lm = None
    depth, normal = obs.depth, obs.normal
    systems = {}
    diagnostics = {}
    for key in ('depth','normals'):
        obs.depth = depth if key=='depth' else None
        obs.normal = normal if key=='normals' else None
        info = obs.equations(s)
        diagnostics.update({k:v for k,v in info.items() if k in
            ('depthConfidence','relativeDepthMm','normalSign','normalDeg','calibratedDeg')})
        # The frontal silhouette has no Z derivative. Omit those zero rows.
        systems[key] = [(a@basis,b) for a,b in obs.rows if np.any(a.data)]
    return s, basis, systems, diagnostics

def published(d, rows, span):
    """Comparison only. Read the unposed exported skin, normalized by eye spacing."""
    from exported import parse
    meshes = dict(parse(ROOT/'exports'/d.name/'face.glb', ('Face','EyeLeft','EyeRight'), neutral=True))
    eyes = []
    for key in ('EyeLeft','EyeRight'):
        eye = meshes[key][0].astype(float)
        eyes.append((eye.min(0)+eye.max(0))/2)
    raw,t,_ = meshes['Face']
    v = (raw-np.mean(eyes,axis=0))*span/abs(eyes[0][0]-eyes[1][0])
    edges = np.c_[t.ravel(),np.roll(t,1,1).ravel()]
    return along(v[:,2],outline(v,edges,-rows))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def run(name, compare=False):
    d = ROOT/'sources'/name
    # Guard the field-only path against accidentally admitting guided scans.
    front_hash = digest(d/'front.png')
    for stem in ('depth','normal','mask','views'):
        receipt = json.loads((d/(stem+'.json')).read_text())
        if receipt['inputs'] != {'front.png':front_hash} or receipt['sha256'] != digest(d/(stem+'.png')):
            raise ValueError('Unexpected conditioning for '+stem)
    fit, span = anchored(d)
    s,basis,systems,diag = relief(fit,span)
    xyz = (s.v-[0,fit.eye_y,fit.eye_z])*100.
    chin = (fit.pts[152,1]-fit.center[1])*100/fit.scale
    rows = np.arange(-.65*span, .90*chin, 1.)
    edges = np.c_[s.tri.ravel(),np.roll(s.tri,1,1).ravel()]
    line = outline(xyz,edges,-rows)
    base = along(xyz[:,2],line)
    anchor = rows < -.25*span
    def align(z):
        return z - np.median(z[anchor])
    west = sheet(d,'west',rows,span)
    # Fit the low frequencies of one profile with an unknown translation.
    B = along(s.stencil@basis,line)
    systems['west'] = [(B-B.mean(0), (west-base)-(west-base).mean())]
    curves = {}
    diagnostics = {}
    def cross(v):
        a,b,c = v[s.tri].transpose(1,0,2)
        return np.cross(b-a,c-a)
    original = cross(xyz)
    for key, inputs in [('template',()),('depth',('depth',)),('normals',('normals',)),
                        ('both',('depth','normals')),('west',('west',)),('all',tuple(systems))]:
        lhs = np.eye(basis.shape[1])*.05
        rhs = np.zeros(len(lhs))
        for cue in inputs:
            for a,b in systems[cue]:
                lhs += a.T@a
                rhs += a.T@b
        z = xyz.copy()
        z[:,2] += s.stencil@(basis@np.linalg.solve(lhs,rhs))
        diagnostics[key] = dict(turnedOver90Deg=int(np.sum((cross(z)*original).sum(1)<0)),
                                maxZChangeMm=round(float(abs(z[:,2]-xyz[:,2]).max()),3))
        curves[key] = align(along(z[:,2],outline(z,edges,-rows)))
    # Neither the east profile nor the production export enters the fit.
    east = align(sheet(d,'east',rows,span))
    if compare:
        curves['export'] = align(published(d,rows,span))
    region = rows>=0
    def mae(z):
        return round(float(np.abs(z-east)[region].mean()),3)
    result = dict(spanMm=span, meshDiagnostics=diagnostics, mapDiagnostics=diag, profilePairDifferenceMm=mae(align(west)),
                  meanErrorMm={key:mae(z) for key,z in curves.items()})
    return result, rows, east, curves

def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names',nargs='+')
    parser.add_argument('--compare-export',action='store_true')
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache'/'mpl'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,len(args.names),figsize=(2.65*len(args.names),5.6),squeeze=False)
    report = {}
    for name,ax in zip(args.names,axes[0]):
        result, rows, east, curves = run(name,args.compare_export)
        report[name] = result
        print(name,result['meanErrorMm'],flush=True)
        for key,label,color,style in [('template','Anchored template','#91949b',':'),
                    ('both','Depth + normals','#d96e15','-'),('all','Maps + one profile','#007e82','-'),
                    ('export','Existing export','#7b4bac','--')]:
            if key in curves:
                ax.plot(curves[key],rows,label=label,color=color,ls=style,lw=1.6)
        ax.plot(east,rows,label='Opposite profile',color='#192029',lw=1.4)
        ax.set_title(name.title(),loc='left',fontweight='bold')
        ax.set_xlim(-26,48)
        ax.set_ylim(max(118,rows.max()+2),-44)
        ax.set_aspect("equal")
        ax.axhline(0,color='#c4c9ce',lw=.8)
        ax.axis('off')
    fig.suptitle('Face profiles  /  front maps and the effect of adding a side view',fontsize=16,x=.035,ha='left')
    fig.set_size_inches(max(8,2.65*len(args.names)),5.6)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=5 if len(args.names)>4 else 3,frameon=False)
    fig.tight_layout(rect=(0,.08,1,.95))
    fig.savefig(args.out/'profiles.png',dpi=145)
    (args.out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    main()
