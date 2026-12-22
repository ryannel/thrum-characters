"""Camera controls using the ankles, toe ends and heel predictions.

Extrinsics are fitted to the body joints first. Check cameras participate in
evaluation only. Assume neither symmetry nor a floor when triangulating.
"""
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from h3_closure import (HOME,HERE,OUTPUT,read,read_mesh,read_build,Camera,atomic,encode)
from h3_optics import prepare,registered,Portrait

FEET=np.array([13,15,16,17,14,18,19,20])


def gauge(photo,anchor):
    """Estimate a single local range origin on shins, excluding every foot ray.

    The unchanged body supplies the common datum. Compute this offset once
    per sensor. Never realign a test surface by its own shape or foot errors.
    """
    from h3_closure import Surface,on_grid
    from h3_check_regions import windows
    v=photo.view
    t=anchor.faces
    subset=t[np.any(anchor.xyz[t,1]<-.44,axis=1)]
    ids,faces=np.unique(subset,return_inverse=True)
    sample=Surface(anchor.xyz[ids],faces.reshape(-1,3).astype('i'),anchor.prior[ids])
    hit,z=on_grid(v.camera,sample,v.z.shape)
    ok=v.valid&(hit>=0)&~windows(photo)['feet']&(v.normal[:,:,2]>.55)
    y,x=np.where(ok)
    world=v.camera.unproject(np.column_stack([x,y,z[y,x]]))
    use=(world[:,1]>-.656)&(world[:,1]<-.555)
    differences=(z-v.z)[y[use],x[use]]
    if len(differences)<120:
        raise ValueError("Need a visible lower leg outside the foot window")
    offset=float(np.median(differences))
    if abs(offset)>.25:
        raise ValueError("Large local depth disagreement")
    return dict(offset=offset,mad=float(np.median(np.abs(differences-offset))),pixels=len(differences))


def solve(views,cameras,count):
    """Fit independent representative positions, in world metres."""
    if not 3<=count<=len(cameras) or len(views)!=len(cameras):
        raise ValueError("Check number of calibrated views")
    samples=np.stack([v['joints'][FEET] for v in views])
    def error(x,end):
        return np.stack([(c.project(x.reshape(-1,3))[:,:2]-samples[i])/c.scale
                         for i,c in enumerate(cameras[:end])])
    first=cameras[0].unproject(np.column_stack([samples[0],np.zeros(len(FEET))]))
    fit=least_squares(lambda x:error(x,count).ravel(),first.ravel(),loss='soft_l1',f_scale=.01)
    if not fit.success:
        raise ValueError("Foot triangulation failed")
    return fit.x.reshape(-1,3),error(fit.x,len(cameras))


def calibration(series,count):
    rows,depths=prepare(series)
    n=len(series['order'])
    output={}
    for amount in (0.,.25,.5,.75,1.,1.25):
        cameras=[registered(r,rows[0],depths,amount) for r in rows]
        xyz,error=solve(rows,cameras,count)
        dist=np.linalg.norm(error,axis=2)*1000
        fit=np.percentile(dist[:count],[50,90])
        test=np.percentile(dist[n:],[50,90])
        gaps=(xyz[[1,5],1]-xyz[[3,7],1])*1000
        length=np.linalg.norm(xyz[[1,5]]-xyz[[3,7]],axis=1)*1000
        print(amount,'fit',np.round(fit,1),'held',np.round(test,1),'incline',np.round(gaps,1),
              'toe to heel',np.round(length,1),flush=True)
        output[str(amount)]=dict(points=xyz.tolist(),fit=fit.tolist(),test=test.tolist(),
                                 differenceMm=gaps.tolist(),lengthMm=length.tolist(),
                                 cameras=[c.record() for c in cameras])
    return output


if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('history',type=Path)
    cli.add_argument('--count',type=int,required=True)
    args=cli.parse_args()
    output=calibration(read(args.history),args.count)
    atomic(OUTPUT/f'ground{args.count}.json',encode(output))
