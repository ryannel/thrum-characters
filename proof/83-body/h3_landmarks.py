"""Calibrate head depth using selected landmarks before committing a front.

This is a distinct experiment from a chronological acquisition. Other
photographs contribute 2D landmark correspondences to the calibration.
Only the front contributes dense silhouette, range and normal pixels here.
"""
from dataclasses import replace
import numpy as np
from h3_closure import Camera, on_grid, digest, HERE, surface
from h3_realign import pose, DIM
from h3_opening import ease,commit
from h3_growth import restore,store
from h3_transverse import detect
from h3_ordered import witness


def ray_offsets(front,points,profiles):
    """Estimate translation on a frontal ray. Do not triangulate the hidden eye."""
    if not np.array_equal(front.R,np.eye(3)):
        raise ValueError('Require a parallel frontal reference')
    estimates=[]
    for job,c,q in profiles:
        ray=c.R[:2,2]*[1.,-1.]
        if np.linalg.norm(ray)<.4 or abs(c.R[2,1])>.18 or c.R[2,2]<-.36:
            continue
        eye=1 if c.R[2,0]>0 else 2
        choose=np.array([0,eye])
        offsets=(q[choose,:2]-c.project(points[choose])[:,:2])/c.scale
        dz=(offsets@ray)/(ray@ray)
        residual=np.linalg.norm(offsets-dz[:,None]*ray,axis=1)
        valid=(q[choose,2]>.5)&(np.abs(dz)<.08)&(residual<.026)
        if not valid.any():continue
        estimates.append(dict(job=job,indices=choose[valid].tolist(),shift=float(np.mean(dz[valid])),
                              weight=float(ray@ray),error=float(np.mean(residual[valid]))))
    if not estimates:
        raise ValueError('Need a reliable oblique or profile for head depth')
    # Give a profile more weight than a near-frontal source. Limit the
    # leverage of a single inconsistent correspondence.
    d=np.array([e['shift'] for e in estimates])
    w=np.array([e['weight'] for e in estimates])
    centre=np.median(d)
    for _ in range(5):
        centre=np.average(d,weights=w/np.sqrt(1.+((d-centre)/.012)**2))
    if abs(centre)>.06:
        raise ValueError('Check calibration before translating the frontal head')
    return dict(observations=estimates,shift=float(centre))


def head(m,view,first,profiles):
    if np.min(first[:3,2])<.6:
        raise ValueError('Head landmarks missing')
    c=view.camera
    hit,z=on_grid(c,m,view.z.shape)
    xy=first[:3,:2]
    x,y=xy.round().astype(int).T
    if np.any(hit[y,x]<0):
        raise ValueError('Expected the eyes and nose to lie on the front')
    points=c.unproject(np.c_[xy,z[y,x]])
    measured=ray_offsets(c,points,profiles)
    shoulder=c.unproject(first[[5,6]])[:,1].mean()
    nose=points[0,1]
    if not .11<nose-shoulder<.3:
        raise ValueError('Check head and shoulder measurements')
    t=ease((m.xyz[:,1]-shoulder)/(nose-shoulder)*1.48)
    xyz=m.xyz.copy()
    xyz[:,2]+=measured['shift']*t
    candidate=replace(m,xyz=xyz.astype('f').astype(float))
    if detect(candidate.xyz,m.faces)[0] or not surface.topology(candidate.xyz,m.faces)['closed']:
        raise ValueError('Invalid head transition')
    return candidate,dict(**measured,shoulder=float(shoulder),nose=float(nose))


def calibrate(cache,start,row,first,indices):
    """Only the listed calibration frames can supply landmark positions."""
    folder,meta=start
    frames=row['frames']
    if (len(indices)!=len(set(indices)) or not indices or
            min(indices)<1 or max(indices)>=row['sequence']['total']):
        raise ValueError('Calibration must be a subset of the chosen inputs')
    src=frames[0]
    points=pose(src['job'],src['shape'][0]//DIM[1])
    profiles=[(f['job'],Camera(**f['camera']),pose(f['job'])[:3]) for f in (frames[i] for i in indices)]
    data=[dict(job=j,camera=c.record(),pixels=q.tolist()) for j,c,q in profiles]
    def solve(out):
        m,_,_=restore(folder)
        m,detail=head(m,first,points,profiles)
        m,p,idx=commit(m,first)
        store(out,m,idx)
        return dict(camera=meta['camera'],alignment=detail,fit=meta['fit'],
                    topology=p.topology(),proof=witness(p,[src]))
    return cache.stage('Calibrate head',dict(code=digest(HERE/'h3_landmarks.py'),
                        front=folder.name,inputs=data),solve)
