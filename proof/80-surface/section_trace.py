"""Audit how each operation changes fixed cross-sections, including hidden layers."""
import numpy as np


def section(v,t,x):
    """Intersect each straddling edge with a measuring plane in model units."""
    h=v[:,0]>x
    support=np.flatnonzero((h[t[:,0]]!=h[t[:,1]])|(h[t[:,0]]!=h[t[:,2]]))
    piece=t[support]
    contours=[]
    for j in range(3):
        a,b=piece[:,j],piece[:,(j+1)%3]
        mask=h[a]!=h[b]
        p,q=v[a[mask]],v[b[mask]]
        contours.append((p+((x-p[:,0])/(q[:,0]-p[:,0]))[:,None]*(q-p))[:,1:])
    return np.vstack(contours)


def measure(v,t,planes):
    result=[]
    for x in planes:
        cut=section(v,t,x)
        if not len(cut):
            result.append(None)
            continue
        result.append(dict(plane=float(x),bottom=float(cut[:,0].min()),top=float(cut[:,0].max()),
                           near=float(cut[:,1].max()),far=float(cut[:,1].min()),
                           thickness=float(np.ptp(cut[:,1]))))
    return result


def trace(s,tag,planes,output,*,stop=19,start=None,recipe=None):
    """Record actual control and shell steps without editing the shipping recipe."""
    import cv2
    from run_pair import CACHE,read,save
    from shape_check import plates,with_tone
    from clay.neutral import neutral
    from clay.sculpt import reconstruct
    from pathlib import Path
    root=Path(__file__).resolve().parents[2]
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    stamp=read(CACHE/tag/"sculpt"/"complete.json")
    cal=stamp["calibration"]
    ops=(recipe or stamp["recipe"])["steps"]
    images=with_tone(s,plates(s,cal))
    span=s.fixture.span
    report=dict(calibration=stamp['calibrationHash'],source=stamp['sheet'],recipe=stamp['recipeSource'],
                planes=list(planes),units="model mm",trace=[])
    if start is None:
        v,t,count,initial=neutral(root/"sources"/s.name,s.path,s.cal,images,debug=True)
        exterior=False
        step=0
        np.savez(CACHE/(output+'-initial.npz'),v=v,t=t,count=count,exterior=exterior)
    else:
        step,stored=start
        with np.load(CACHE/(stored+'.npz')) as file:
            v,t,count,exterior=file['v'],file['t'],int(file['count']),bool(file['exterior'])
    def record(label):
        samples=measure(v,t,planes)
        report['trace'].append(dict(step=step,name=label,planes=samples))
        print('Section',step,label,*(round(i['thickness'],2) if i else None for i in samples),flush=True)
        save(CACHE/(output+'.json'),report)
    record('start')
    # The state through the first solid / global passes consists of
    # geometry, winding and one fixed termination. Later constrained
    # stages carry snapshots and are intentionally not split into calls.
    assert not any(k in ('snapshot','retain','clearance') for k,_ in ops[:stop])
    cuff=[data for data in ops[:step] if data[0]=='sleeve']
    while step<stop:
        op=ops[step]
        v,t,count,log,exterior=reconstruct(v,t,count,images,span,[*cuff,op],exterior=exterior,debug=True)
        step+=1
        if op[0]=='sleeve': cuff=[op]
        record(op[0])
        if step in (2,4,9,14,18,19,stop):
            np.savez(CACHE/(output+'-'+str(step)+'.npz'),v=v,t=t,count=count,exterior=exterior)

