"""Silhouette scale estimation on known, occluding and tilted scenes."""
from common import HERE, ROOT, save, sha, np
from dataclasses import replace
from scipy.spatial.transform import Rotation
from depth.rays import View, interior, digest
from depth.camera import Camera
from depth.epipolar import strips,fit
from raster import raster
from base import normals
from control import ellipsoid
import body
import free


def draw(v,t,key,yaw,pitch,roll,rate):
    R = Rotation.from_euler('ZXY',[roll,pitch,yaw],degrees=True).as_matrix()
    p = Camera(R,rate,[0.,0.,0.]).project(v)
    low = np.floor(p[:,:2].min(0))-3
    high = np.ceil(p[:,:2].max(0))+4
    cam = Camera(R,rate,np.r_[-low,0.])
    h,_,z = raster(cam.project(v),t,*map(int,high-low))
    m = h>=0
    assert not m[[0,-1]].any() and not m[:,[0,-1]].any()
    return View(key,cam,z,interior(m),foreground=m)


def summary(x):
    return dict(median=float(np.median(abs(x))),p95=float(np.percentile(abs(x),95)),
                signed=float(np.median(x)),worst=float(np.max(abs(x))),n=len(x))


def known(title,v,t,rate):
    # The estimator receives the corrupted map and silhouette views only.
    v = v-.5*(v.max(0)+v.min(0))
    views = {k:draw(v,t,k,yaw,pitch,roll,rate) for k,yaw,pitch,roll in [
        ('front',0,0,0),('left',-90,0,0),('right',90,0,0),
        ('NW',-45,12,-2),('NE',45,-11,2),('SW',-135,17,1),('SE',135,-8,3),
        ('withheld',-70,16,5)]}
    truth = views['front']
    k0,h0 = 1.31,-.048*np.ptp(v,axis=0).max()
    src = replace(truth,z=(truth.z.astype(float)-h0)/k0)
    def row(q):
        return strips(src,q.name,q.camera,q.foreground)
    peers = {k:row(q) for k,q in views.items() if k!='front'}
    tilted = [peers[k] for k in ('NW','NE','SW','SE')]
    perpendicular = [peers[k] for k in ('left','right')]
    # Use a wrong orientation but the original, unmoved silhouette.
    wrong = []
    for key in ('left','right'):
        o = views[key]
        rot = Rotation.from_euler('Y',17.,degrees=True).as_matrix()
        wrong.append(row(replace(o,camera=Camera(o.camera.R@rot,rate,o.camera.offset))))
    settings = {'wrong':dict(scale=1.,bias=0.),'known':dict(scale=k0,bias=h0),
                'tilted':fit(tilted),'perpendicular':fit(perpendicular),'mislabelled':fit(wrong)}
    record = dict(goal=digest(v),triangles=digest(t),rate=rate,
             cameras={k:dict(camera=o.camera.record(),mask=digest(o.foreground)) for k,o in views.items()},
             valid=digest(src.valid),codes=digest(src.z),decode=[k0,h0],results={})
    for key,p in settings.items():
        obs = record['results'][key] = dict(parameters=p)
        slope,bias = p['scale'],p['bias']
        residual = slope*src.z[src.valid]+bias-truth.z[src.valid]
        obs['error'] = summary(residual)
        obs['horizontalPx'] = summary(residual*rate)
        w = peers['withheld']
        obs['withheldPx'] = summary(w.residual(slope,bias)[w.usable]*rate)
        print(title,key,'slope',round(slope,5),'offset',round(bias,5),
              'ray error median p95 px',*[round(obs['horizontalPx'][u],4) for u in ('median','p95')],
              'held median px',round(obs['withheldPx']['median'],4),flush=True)
    for k in ('perpendicular','tilted'):
        assert not settings[k]['endpoint']
        assert record['results'][k]['error']['median']<record['results']['wrong']['error']['median']
    return record


def run():
    record = dict(program=sha(HERE/'scale_control.py'),design=sha(HERE/'scale-protocol.md'),
                 solver=sha(ROOT/'pipeline/depth/epipolar.py'),cases={})
    v,t = ellipsoid(500,[0.,0.,0.],[70.,110.,88.])
    x,y,z = v.T
    f = 3.5*np.exp(-((x-14)**2+(y+5)**2)/150)*(z>0)
    v = v+normals(v,t)*(f+4*np.sin(x/35+z/61)*np.cos(y/45))[:,None]
    record['cases']['solid'] = known('solid',v,t,2.)
    _,_,t,_,_,v,_ = free.problem()
    used,inv = np.unique(t,return_inverse=True)
    record['cases']['head'] = known('head',v[used],inv.reshape(t.shape),2.)
    v,t = body.dressed()
    record['cases']['body'] = known('body',v,t,350.)
    save(HERE/'control/scale.json',record)


if __name__=='__main__':
    run()
