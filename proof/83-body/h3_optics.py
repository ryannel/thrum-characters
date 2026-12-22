"""Independently test a single finite lens per photographic observation.

The point-map intrinsics describe a predictor, not necessarily the colour
camera. Check landmark correspondence away from the calibration sites
before giving this model any weight in a reconstruction.
"""
import argparse
from dataclasses import replace
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from h3_closure import (HOME, HERE, Camera, read_build, read, OUTPUT, atomic, encode, digest)
from h3_cameras import DIM, RAW, PAIRS
from depth.section import Portrait


def fit(points,mask):
    h,w = mask.shape
    if points.shape!=(h,w,3):
        raise ValueError("Check point map dimensions")
    good = mask & np.isfinite(points).all(axis=2)&(points[:,:,2]>0.)
    if not good.any():
        raise ValueError("Missing range support")
    good &= np.abs(points[:,:,2]-np.median(points[:,:,2][good]))<.85
    y,x = np.where(good)
    # Reserve entire blocks at separated locations instead of individual pixels.
    test = ((x//17+3*(y//17))%5)==0
    if min(test.sum(),(~test).sum())<100:
        raise ValueError("Need independent blocks")
    q = points[y,x].astype(float)
    uv = np.c_[x,y]
    def trial(x):
        weight = (~test).astype(float)
        for _ in range(4):
            def mean(a):
                return np.sum(weight[:,None]*a,axis=0)/np.sum(weight)
            a,b = x-mean(x),uv-mean(uv)
            scale = np.sum(weight[:,None]*a*b)/np.sum(weight[:,None]*a*a)
            offset = mean(uv)-scale*mean(x)
            residual = np.linalg.norm(scale*x+offset-uv,axis=1)
            weight = np.where(test,0.,1./np.sqrt(1.+(residual/2.5)**2))
        if not np.isfinite(scale) or scale<=0:
            raise ValueError("Invalid sensor scale")
        return dict(f=float(scale),center=offset.tolist(),sample=int(test.sum()),
                    median=float(np.median(residual[test])),p90=float(np.percentile(residual[test],90)))
    return dict(parallel=trial(q[:,:2]),perspective=trial(q[:,:2]/q[:,2:]))


def sensors(record,home=HOME):
    files = read(HERE/'h3-turns.json')['files']
    out=[]
    for f in record['frames']:
        root = RAW/f['job']
        path = home/'review'/f['images']['mask']
        if (digest(root/'fields.npz')!=files[f['job']]['fields.npz'] or digest(path)!=path.stem
                or path.name!=f['images']['mask']):
            raise ValueError("Source changed during camera check")
        mask = cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
        inside = cv2.erode(cv2.resize(mask,DIM,interpolation=cv2.INTER_NEAREST),np.ones((9,9),'uint8'))>0
        ratio = np.array(f["shape"][::-1])/DIM
        with np.load(root/'fields.npz',allow_pickle=False) as t:
            xyz = t['pointmap']
            pose = t['pose']
            fit_ = fit(xyz,inside&(t['normal'][:,:,2]>.5))
        xy = (pose[:,:2]*DIM+.5)*ratio-.5
        out.append(dict(name=f['name'],joints=xy,base=Camera(**f['camera']),shape=f['shape'],
                        focal=fit_['perspective']['f']*ratio[0],prediction=fit_))
    return out


def camera(row,base,amount):
    if not amount:
        return base
    center=(np.array(row['shape'][::-1])-1.)*.5
    k = amount*base.scale/row['focal']
    return Portrait(base.R,base.scale,base.offset,center,k)


def registered(row,first,depths,amount):
    front = camera(first,first['base'],amount)
    if row is first:
        return front
    reference = front.unproject(np.c_[first['joints'][PAIRS],depths])
    base = row['base']
    target = row['joints'][PAIRS]
    def model(p):
        r = Rotation.from_rotvec(p[:3]).as_matrix()@base.R
        c = Camera(r,base.scale*np.exp(p[3]),base.offset+np.r_[p[4:]*base.scale,0.])
        return camera(row,c,amount)
    bounds = np.array([.15,.18,.1,.07,.055,.055])
    def objective(p):
        pixels = model(p).project(reference)[:,:2]
        return np.r_[((pixels-target)/base.scale).ravel(),.017*p/bounds]
    solve = least_squares(objective,np.zeros(6),bounds=(-bounds,bounds),loss='soft_l1',f_scale=.014)
    if not solve.success:
        raise ValueError("Joint fit did not converge")
    return model(solve.x)


def epipolar(first,other,xy,uv,limit=.24):
    """Minimum correspondence error anywhere along a bounded reference ray."""
    a,b = [other.project(first.unproject(np.c_[xy,np.full(len(xy),z)]))[:,:2]
           for z in (-limit,limit)]
    ray=b-a
    t=np.sum((uv-a)*ray,axis=1)/np.maximum(np.sum(ray*ray,axis=1),1.e-10)
    predicted = a+np.clip(t,0.,1.)[:,None]*ray
    return np.linalg.norm(predicted-uv,axis=1)/other.scale


def trial(rows,depths,amount):
    first=rows[0]
    cameras=[registered(row,first,depths,amount) for row in rows]
    world = cameras[0].unproject(np.c_[first['joints'][PAIRS],depths])
    checks={}
    for i,(r,c) in enumerate(zip(rows,cameras)):
        j = r["joints"]
        residual = np.linalg.norm(c.project(world)[:,:2]-j[PAIRS],axis=1)/c.scale
        gap = epipolar(cameras[0],c,first['joints'],j)
        checks[r["name"]]=dict(camera=c.record(),train=float(np.median(residual)),
                              head=gap[:5].tolist(),feet=gap[15:21].tolist(),
                              tips=gap[[21,25,29,33,37,42,46,50,54,58]].tolist())
    return checks


def prepare(series):
    from h3_cameras import prepare_front, read_photo, centres
    record=read_build(HOME,series["builds"][series["stages"][-1]['log']['view']])
    raw=read_photo(series["order"][0],read(HERE/'h3-turns.json')['files'],record['span'],
                   factor=series["options"].get('factor',1))
    first=prepare_front(raw)
    if first.view.camera.record()!=record['frames'][0]['camera']:
        raise ValueError("Changed first camera")
    return sensors(record),centres(first)[:,2]


def compare(series,amounts=(0.,.25,.5,.75,1.)):
    rows,z = prepare(series)
    result = dict(source=series['order'],prediction={r['name']:r['prediction'] for r in rows},fits={})
    for amount in amounts:
        report = trial(rows,z,amount)
        result["fits"][str(amount)] = report
        for label,active in [('fit',rows[1:len(series['order'])]),('check',rows[len(series['order']):])]:
            if not active:
                continue
            print(amount,label,' · '.join(k+' '+str(round(float(1000*np.median(
                np.array([report[r['name']][k] for r in active]))),2)) for k in ('train','head','feet','tips')))
    return result


def surface_check(series,report,control,n=6):
    """Matched newly registered controls. Original cameras remain available."""
    from h3_cameras import View
    from h3_closure import close, observations, read_mesh, checks, LIMIT
    from depth.section import raster_camera
    class Field(View):
        def render(self,v,t):
            return raster_camera(self.camera,self.camera.project(v),t,*self.z.shape[::-1])
    raw,working=observations(HOME,series,read(HERE/'h3-turns.json')['files'])
    models={'original':read_mesh(HOME,read_build(HOME,control))}
    frames={'original':raw}
    for k,data in report['fits'].items():
        def view(v):
            record=data[v.name]['camera']
            return replace(v,camera=(Portrait if 'center' in record else Camera)(**record))
        frames[k]=[Field(**vars(view(v))) for v in raw]
        models[k]=close([view(e) for e in working[:n]],.006)
    def values(row):
        return [row['iou'],row['depth']['within'],row['angle']['within']]
    output={}
    for lens,sensors in frames.items():
        output[lens]={}
        for key,model in models.items():
            groups=[sensors[:n],sensors[len(working):]] if key in (lens,'original') else [[],sensors[len(working):]]
            scores = []
            for selection in groups:
                stats = checks.measure(model,selection,LIMIT)
                scores.append(np.round(100*np.mean([values(s) for s in stats.values()],axis=0),2).tolist() if stats else [])
            print('lens',lens,'model',key,*scores,flush=True)
            output[lens][key]=scores
    return output


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('history',type=Path)
    cli.add_argument('--compare',help="Compare reloaded parallel control and fitted lens estimates")
    args=cli.parse_args()
    series=read(args.history)
    result=compare(series)
    if args.compare:
        result['screening']=surface_check(series,result,args.compare)
    atomic(OUTPUT/(args.history.stem+"-optics.json"),encode(result))
