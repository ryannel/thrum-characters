"""Known signed ridges, occlusions and colour leakage for the relief experiment."""
import numpy as np

from h3_relief_fit import relief,face_geometry
from depth.section import Portrait


def fixture(k=.34):
    # Same fine sampling as a hand. Choose one shape, then suppress the
    # fine component in the starting depth. All distances in metres.
    h,w = 53,65
    y,x = np.indices((h,w))
    j = y*w+x
    i = j[:-1,:-1].ravel()
    tri = np.vstack([np.column_stack([i,i+w,i+1]),np.column_stack([i+1,i+w,i+1+w])])
    cam = Portrait(np.eye(3),3000.,[32.,26.,0.],[28.,22.],k)
    s = cam.scale
    base = .093+.00016*(x-32.)+.00008*(y-26.)
    phase = (x+y*.3-33.)*2.*np.pi/12.
    bump = .00022*np.cos(phase)
    truth = base+bump
    chart = np.column_stack([x.ravel(),y.ravel(),base.ravel()])
    xyz = cam.unproject(chart)
    planes = face_geometry(xyz,tri)[0]@cam.R.T
    def field(z,slope):
        du = (-.00016-slope)*s
        dv = (.00008+.3*slope)*s
        # The underlying surface is z(u,v), so use the change in
        # physical ray position to obtain an analytical camera normal.
        n = 1.-k*z+k*((x-cam.center[0])*du-(y-cam.center[1])*dv)/s
        return relief.unit(np.stack([du,dv,n],axis=2))
    field_true = field(truth,-.00022*np.sin(phase)*2.*np.pi/12.)
    full = field(base,np.zeros_like(base))
    body = ((x%3==0)&(y%3==0)).ravel()
    job = dict(cam=cam,chart=chart,faces=tri,planes=planes,field=field_true,
               normal=full.reshape(-1,3),measured=body,first=base.ravel(),repeat=base.ravel(),scale=1000.)
    return job,truth,bump


def score(k):
    job,truth,bump = fixture(k)
    base = job["chart"][:,2].reshape(bump.shape)
    core = np.s_[12:-12,12:-12]
    def measure(z):
        a,b = (z-base)[core],bump[core]
        return dict(ratio=round(float((a*b).sum()/(b*b).sum()),6),
                    errorUm=round(float(np.sqrt(((a-b)**2).mean())*1.e6),4),
                    falseUm=round(float(abs(a).max()*1.e6),4))
    out = dict(start=measure(base))
    for label,opts in (("shortspan",dict(spans=((2,1.),))),("multispan",{}),("safespan",dict(limit=10.))):
        ids,z,_ = relief.adjust(**job,**opts)
        fitted = base.copy()
        fitted.ravel()[ids] = z
        out[label] = measure(fitted)
    return out
