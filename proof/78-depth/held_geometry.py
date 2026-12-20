"""Calibrate six extra cameras on the clean target before evaluating any fit.

The four main and previous withheld poses use their existing certificates.
Every high-pass comparison uses exactly the absolute tolerance of that
camera, even though subtracting a local average can add two errors.
"""
from common import np,HERE,ROOT,CACHE,read,sha,save
from depth.rays import digest
from depth.evaluate import evaluate
from depth.camera import Camera
from control import MAIN,DEST,camera,observe,precision
from clay.verify import Rig
from free import problem
from sculpt.finish import storage
import sys

MORE={'left45':(-45.,0.),'left135':(-135.,0.),'right135':(135.,0.),'right45':(45.,0.),
      'above':(0.,90.),'below':(0.,-90.)}
LIMITS=DEST/'unseen-precision.json'


def rig():
    body,v,t,obs,maps,target,pick=problem()
    previous=read(DEST/'free-precision.json')
    assert previous['source']['goal']==digest(target)
    extra=[]
    for key,(yaw,tilt) in MORE.items():
        basic=camera(yaw,tilt,2.,(343.57,343.45,0.))
        c=Camera(basic.R,basic.scale,basic.offset+(np.array([0,0,80])@basic.R.T)*[2.,-2.,1.])
        extra.append(observe(key,c,target,t,size=(704,704)))
    info=dict(original=sha(DEST/'free-precision.json'),code=sha(HERE/'held_geometry.py'),
              extra={o.name:o.record() for o in extra},goal=digest(target),faces=digest(t),radiiMm=[6.,1.5])
    return info,target,t,obs,extra


def calibrate():
    info,target,t,obs,extra=rig()
    # No fitted positions or exports enter the calibration.
    info.update(bounds=precision(target,t,extra))
    if LIMITS.exists():
        assert read(LIMITS)==info
    else:
        save(LIMITS,info)
    for k,data in info['bounds'].items():
        print('Calibrated',k,data['interior'],'samples',data['tolerance'],'mm')
    print('Certificate',sha(LIMITS))


def measure():
    info,target,t,previous,extra=rig()
    cert=read(LIMITS)
    assert all(cert[k]==v for k,v in info.items())
    bounds={**read(DEST/'free-precision.json')['precision'],**cert['bounds']}
    result=dict(calibration=sha(LIMITS),inputs={},limits=bounds,fits={})
    files={
        'goalStored':None,
        'bounded':CACHE/'bounded-control.glb',
        'continuation':CACHE/'continuation-hm.glb',
        'mutual':CACHE/'mutual-control/continuation-hm.glb',
        'fixed':CACHE/'continuation-fixed.glb',
        'absent':CACHE/'continuation-absent.glb',
    }
    for key,path in files.items():
        if path is None:
            v=storage(target)
        else:
            v=Rig(path).parts['Skin'][0]
            result['inputs'][key]=sha(path)
        out={}
        for o in [*previous,*extra]:
            hit,_,z=o.render(v,t)
            tolerance=bounds[o.name]['tolerance']
            scales=[(label,r,tolerance) for label,r in zip(('local','fine'),info['radiiMm'])]
            stats,_=evaluate(o,hit,z,tolerance,bands=scales)
            h,_,_=o.render(target,t)
            diff=(hit!=h)&o.valid
            stats.update(faceChanged=int(diff.sum()),expectedFaces=digest(h),actualFaces=digest(hit))
            if diff.any():
                y,x=np.unravel_index(np.where(diff,abs(z-o.z),-1.).argmax(),diff.shape)
                stats['firstChange']=dict(x=x,y=y,truth=h[y,x],actual=hit[y,x],measured=o.z[y,x],
                                          rendered=None if hit[y,x]<0 else z[y,x])
            out[o.name]=stats
            print(key,o.name,'failed',*[stats[k]['valid']-stats[k]['agreeing'] for k in ('depth','local','fine')],
                  'different face',stats['faceChanged'],'worst',stats['depth']['worstObserved'],flush=True)
        result['fits'][key]=out
    save(DEST/'unseen.json',result)


if __name__=='__main__':
    {'calibrate':calibrate,'measure':measure}[sys.argv[1]]()
