"""Calibrate the low photo locally. Check a withheld landmark each time.

A lifted heel in a low-angle generation is an articulation change. A camera
estimated this way applies only to its own sole, never to the body history.
"""
from dataclasses import replace
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from h3_closure import (HOME, HERE, OUTPUT, read, read_build, read_mesh, read_photo, on_grid,
                        Surface, atomic, encode)
from h3_ground import FEET,Portrait
from depth.registration import distance


def ankle_pose(camera,pivot,p):
    """Rotate about the foot, projecting its pivot at a specified pixel shift."""
    r=camera.R@Rotation.from_rotvec(p[:3]).as_matrix()
    c=replace(camera,R=r,scale=camera.scale*np.exp(p[3]))
    residual=camera.project(pivot)[:2]+p[4:]-c.project(pivot)[:2]
    dz=1.-c.inverse_distance*(pivot@c.R[2])
    return replace(c,offset=c.offset+np.r_[residual*dz,0.])


def contour(mesh,cam,shape,sign):
    """Visible projected samples, excluding the artificial crop at the shin."""
    hit,z=on_grid(cam,mesh,shape)
    mask=hit>=0
    edge=mask&~ndi.binary_erosion(mask,np.ones((3,3),bool))
    y,x=np.where(edge)
    xyz=cam.unproject(np.column_stack([x,y,z[y,x]]))
    use=(xyz[:,1]<-.69)&(xyz[:,0]*sign>0.)
    return xyz[use]


def feet_only(model):
    v,t=model.xyz,model.faces
    ids,faces=np.unique(t[np.all(v[t,1]<-.63,axis=1)],return_inverse=True)
    return Surface(v[ids],faces.reshape(-1,3).astype('i'),model.prior[ids])


def register(cam,world,observed,use,mask,mesh,sign,*,rounds=5):
    """Solve landmark reprojection first. Then add distances to the outline."""
    ref=world[use]
    if len(ref)<3:
        raise ValueError("Check sole support")
    centre=world.mean(0)
    # Pitch, yaw, roll, log scale, image-plane translation
    bound=np.r_[.74,.61,.45,.27,85.,85.]
    p=np.zeros(6)
    d=distance(mask).astype(float)
    log=[]
    for i in range(rounds+1):
        outline=contour(mesh,ankle_pose(cam,centre,p),mask.shape,sign) if i else None
        def objective(q):
            c=ankle_pose(cam,centre,q)
            error=c.project(ref)[:,:2]-observed[use]
            terms=[error.ravel(),q/bound*5.]
            if outline is not None:
                if len(outline)<80:
                    raise ValueError("Not enough visible outline")
                pix=c.project(outline)[:,:2]
                r=ndi.map_coordinates(d,pix[:,::-1].T,order=1,mode='nearest')
                terms.append(r*np.sqrt(400./len(r)))
            return np.concatenate(terms)
        result=least_squares(objective,p,bounds=(-bound,bound),loss='soft_l1',f_scale=4.,max_nfev=100)
        if not result.success:
            raise ValueError("Sole registration diverged")
        p=result.x
        c=ankle_pose(cam,centre,p)
        delta=np.linalg.norm(c.project(world)[:,:2]-observed,axis=1)
        log.append(delta.tolist())
    return c,dict(pose=p.tolist(),residual=log)


def evaluate(model,photo,world,camera,*,rounds=5):
    xy=photo.joints[FEET,:2]
    if np.min(photo.joints[FEET,2])<.5:
        raise ValueError("Need all foot anchors")
    mesh=feet_only(model)
    done=[]
    for i,sign in enumerate([1.,-1.]):
        ids=np.arange(4)+4*i
        points=world[ids]
        obs=xy[ids]
        def one(select):
            return register(camera,points,obs,select,photo.view.foreground,mesh,sign,rounds=rounds)
        all_=np.ones(4,bool)
        chosen,info=one(all_)
        leave=[]
        for j in range(4):
            alt=one(np.arange(4)!=j)[1]
            leave.append([r[j] for r in alt['residual']])
        body=np.linalg.norm(camera.project(points)[:,:2]-obs,axis=1)
        record=dict(camera=chosen.record(),fit=info,leave=leave,body=body.tolist())
        print(i,'body',np.round(body,1),'joint only',np.round(np.array(leave)[:,0],1),
              'held',np.round(np.array(leave)[:,-1],1),'in sample',np.round(info['residual'][-1],1),
              'angle',np.round(np.degrees(info['pose'][:3]),1),flush=True)
        done.append(record)
    return done


def added(row,original):
    """Promote only the dedicated low exposure to a supplementary input."""
    frame=next(f for f in original['frames'] if f['name']=='Low')
    held={q['job'] for q in row['frames'] if q['name'] in row['closure']['control']}
    if frame['job'] in held or frame['used'] or any(q['job']==frame['job'] and q['used'] for q in row['frames']):
        raise ValueError("Check exposure already used, or off limits")
    return dict(frame,used=True)


def adjust(model,visible,frame,records,*,length=.012,taper=2,constrained=True):
    """Use one view of each sole and taper weights where it meets previous hits."""
    from h3_palm import Sensor,ease,patch,solve
    from h3_clearance import clear
    from h3_closure import surface,normal_fit
    sensor=Sensor(frame)
    v,t=model.xyz,model.faces
    changed=v.copy()
    reports=[]
    for i,tag in enumerate(('_footA','_footB')):
        cam=Portrait(**records[i]['camera'])
        limb=(v[:,0]>0.) if i==0 else (v[:,0]<0.)
        gate=ease((-.68-v[:,1])/.052)*limb
        ids,f=patch(t,gate)
        original=v[ids]
        mesh=Surface(original,f,model.prior[ids])
        hit,z=on_grid(cam,mesh,frame['shape'])
        q=cam.project(original)
        x,y=np.rint(q[:,:2]).astype(int).T
        if ((x<0)|(x>=hit.shape[1])|(y<0)|(y>=len(hit))).any():
            raise ValueError("Cropped sole")
        normal,confidence=sensor.field(tag)(q[:,:2])
        coverage=(hit[y,x]>=0)*ease(1.3-(z[y,x]-q[:,2])/.006)
        graph=surface.average(f,len(ids))
        weight=(~visible[ids]).astype('f')
        for _ in range(taper):
            weight=np.minimum(weight,graph@weight)
        use=weight*gate[ids]*coverage
        print(tag,'editable',int((weight>.9).sum()),'visible',int((coverage>.9).sum()),
              'joint',int(((use>.9)&(confidence>.94)).sum()),flush=True)
        direction=cam.origin+cam.R[2]/cam.inverse_distance-original.mean(0)
        direction/=np.linalg.norm(direction)
        right=cam.R[0]-direction*(cam.R[0]@direction)
        right/=np.linalg.norm(right)
        basis=np.stack([right,np.cross(direction,right),direction])
        start=(original@basis.T).astype('f').astype(float)
        target=normal@cam.R@basis.T
        if constrained:
            import h3_boundary_fit
            new,info=h3_boundary_fit.solve(start,f,use,target,confidence,length=length)
        else:
            new,info=solve(start,f,use,(target,confidence),(-target,confidence*0.),
                           iterations=3,fair=15,mode='front',protect='none',length=length)
        candidate=normal_fit.guarded_update(original,f,(new-start)@basis)
        safe=clear(original,f,candidate,tag='sole')
        changed[ids]=safe
        reports.append(dict(eligible=int((use>.5).sum()),moved=int(np.any(safe!=original,axis=1).sum()),**info))
    return changed,reports
