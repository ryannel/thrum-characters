"""Small full-length control. The model frame in this test is metres."""
import cv2
from scipy import sparse
from common import ROOT, HERE, read, save, np
from control import MAIN, DEST, observe, camera, roundtrip
from clay.rig import patches, GARMENTS
from base import human, attached, triangles, T, obj, normals
from raster import raster
from depth.rays import coverage
from depth.evaluate import summarize, residual
from depth.fusion import solve, basis


def dressed():
    base = human(read(ROOT/'templates/recipe.json'))
    ids,q,_ = patches(base)
    v,t = base[ids]*.1, triangles(q)
    for path in GARMENTS.values():
        u = attached(path,base)*.1
        f = triangles(obj(T/path/(path.split('/')[-1]+'.obj'))[2])
        t = np.vstack([t,len(v)+f])
        v = np.vstack([v,u])
    return v-.5*(v.max(0)+v.min(0)),t


def support(o,v,t):
    h,_,_ = o.render(v,t)
    return np.bincount(t[h[o.valid]].ravel(),minlength=len(v))


def problem():
    v,t = dressed()
    axes = normals(v,t)
    cameras = {key:camera(angle,0,350,(260.,330.,0.)) for key,angle in
               zip((*MAIN,'extra'),(0,-90,180,90,45))}
    cameras['close'] = camera(0,0,2100,(260.,1720.,0.))

    def capture(p):
        return {key:observe(key,cam,p,t,(520,660)) for key,cam in cameras.items()}

    blank = capture(v)
    counts = {key:support(o,v,t) for key,o in blank.items()}
    main = sum(counts[k] for k in MAIN)
    # Choose the best sampled invisible patches *before* perturbing the model.
    side = int(np.argmax((main==0)*counts['extra']))
    face = int(np.argmax((main+counts['extra']==0)*(v[:,1]>.62)*counts['close']))
    ids = np.r_[np.flatnonzero(main>100)[::9],side,face]
    stencil = sparse.eye(len(v),format='csr')[:,ids]
    maps = basis(axes[ids],stencil)
    amplitudes = .001*np.sin(np.arange(len(ids))*1.37)
    amplitudes[-2:] = .002,.0003
    target = v.copy()
    target[ids] += amplitudes[:,None]*axes[ids]
    captures = capture(target)
    hits = {key:support(o,target,t)[[side,face]].tolist() for key,o in captures.items()}
    # Ablate the near sleeve from a side render. Count rays where a farther
    # torso triangle is revealed, by identity and a strict depth gap.
    view = captures['left']
    cam = view.camera
    center = target[t].mean(1)
    sleeve = (center[:,0]>.18)&(center[:,1]>.03)&(center[:,1]<.59)
    torso = (abs(center[:,0])<.17)&(center[:,1]>.03)&(center[:,1]<.52)
    h,_,d = view.render(target,t)
    ht,_,dt = view.render(target,t[torso])
    hidden = view.valid & (ht>=0) & sleeve[h] & (d>dt+.01)
    assert hidden.any()
    area,seen = coverage(target,t,captures.values())
    blind = np.maximum.reduce([seen[k] for k in MAIN])==0
    report = dict(units='m',unknowns=len(ids),meshVertices=len(v),triangles=len(t),
                  scale={k:o.camera.scale for k,o in captures.items()},
                  hitsAtObliqueAndClose=hits,vertices=[side,face],injected=amplitudes[-2:],
                  armOverTorso=int(hidden.sum()), extraOnlyAreaM2=float(area[blind]@seen['extra'][blind]),fits={})
    return v,t,captures,maps,report,ids,axes,amplitudes,target,hidden


def body(*,fit=solve,dest=DEST,prefix=''):
    v,t,captures,maps,report,ids,axes,amplitudes,target,hidden = problem()
    side,face = report['vertices']
    hits = report['hitsAtObliqueAndClose']
    for key,group in [('four',MAIN),('five',(*MAIN,'extra')),('mixed',tuple(captures))]:
        p,steps = fit(v,t,[captures[k] for k in group],maps,iterations=9)
        (out,tri),digest = roundtrip(prefix+'body-'+key,1000*p,t)
        out *= .001
        diff = np.sum(axes[ids]*(out[ids]-v[ids]),axis=1)
        stats = report['fits'][key] = dict(recovered=diff[-2:],export=digest,
            step=[s['maxStep'] for s in steps],errorP95=float(np.percentile(abs(diff-amplitudes),95)),rays={})
        for label,o in captures.items():
            hit,_,d = o.render(out,tri)
            stats['rays'][label] = summarize(residual(o,hit,d),o.valid,1.e-5)
        print(key,'recovered (m)',diff[-2:], 'P95 control error',stats['errorP95'])
    save(dest/'body.json',report)
    canvas = []
    for key in ('front','left','extra','close'):
        o = captures[key]
        img = cv2.applyColorMap(np.uint8(np.clip((o.z+.51)*250,0,255)),cv2.COLORMAP_VIRIDIS)
        img[~o.valid] = [32,28,21]
        if key=='left':
            img[hidden] = [40,151,255]
        if key in ('extra','close'):
            x,y = np.rint(o.camera.project(v[side if key=='extra' else face])[:2]).astype(int)
            cv2.circle(img,(x,y),22,(0,213,255),3,cv2.LINE_AA)
        cv2.putText(img,key,(18,43),cv2.FONT_HERSHEY_SIMPLEX,1.,(240,240,240),2,cv2.LINE_AA)
        canvas.append(img)
    cv2.imwrite(str(dest/'body.jpg'),np.hstack(canvas))
    assert hits['extra'][0]>0 and hits['close'][1]>0 and not hits['extra'][1]
    assert all(not sum(hits[k]) for k in MAIN)
    assert np.max(abs(report['fits']['four']['recovered']))<1e-6
    assert np.max(abs(report['fits']['five']['recovered']-[.002,0]))<1e-6
    assert np.max(abs(report['fits']['mixed']['recovered']-amplitudes[-2:]))<1e-6


if __name__=='__main__':
    body()
