"""Audit what actually occludes the teeth during speech in an exported head.

All distances in this diagnostic are in the puppet's pupil frame. Some
occlusion is anatomical. Do not equate an uncovered tooth with a good fit.
Compare the same views, lip support checks and rendered motion as a group.
"""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from check_corners import trace
from capture_set import digest
from exported import parse
from raster import raster,interp
from workflow import write

ROOT=Path(__file__).resolve().parents[1]
PARTS=('Face','Teeth','Gingiva','Tongue','Mouth')


def speech(expressive,rate,root=ROOT):
    js="""import {frame,duration,resolveMouth} from './web/performance.js'
    import {studyPoses} from './web/poses.js'
    const rate=Number(process.argv[1]),expressive=process.argv[2]==='yes'
    const n=Math.round(duration.Speech*rate)
    const at=t=>frame('Speech',duration.Speech*t,1,expressive).weights
    const probes={A:resolveMouth(studyPoses.A),E:resolveMouth(studyPoses.E),
      spread:at(.13793),open:at(.07586),handoff:at(.42931)}
    const sweep=Array.from({length:n+1},(_,i)=>at(i/n))
    console.log(JSON.stringify({probes,sweep,seconds:duration.Speech}))"""
    return json.loads(subprocess.check_output(
        ['node','--input-type=module','-e',js,str(rate),'yes' if expressive else 'no'],cwd=root))


def occluders(fields,rate):
    """Compare the first hit to the nearest surface behind it.

    A wedge of lining can look like the tongue. Recompute the z winner
    with just the lining removed. The lips and gums are still present.
    """
    wall=fields['Mouth']
    other=np.maximum.reduce([field for name,field in fields.items() if name!='Mouth'])
    ahead=wall>other+.016
    front=ahead&(other>-9999.)
    # Looking across the mouth, the lining can hide the far lip and
    # continue past the head. Separate that from a supported opening
    # which would be enclosed by the face with the lining removed.
    skin=front&(fields['Face']==other)
    blank=other<-9999.
    overhang=ahead&blank
    if overhang.any():
        from cv2 import connectedComponents
        _,components=connectedComponents(blank.astype('B'),connectivity=4)
        outside=np.unique(np.r_[components[0],components[-1],components[:,0],components[:,-1]])
        overhang&=np.isin(components,outside)
    def area(mask):return round(float(np.count_nonzero(mask)/rate**2),4)
    tooth=(fields['Teeth']==other)&(other>-9999.)
    tongue=(fields['Tongue']==other)&(other>-9999.)
    teeth=front&tooth
    blade=front&tongue
    width=(teeth|blade).sum(1).max()/rate
    return dict(wallOverTeethMm2=area(teeth),wallOverTongueMm2=area(blade),
                wallOverSkinMm2=area(skin),wallPastContourMm2=area(overhang),
                wallAcrossRimMm=round(float((skin|overhang).sum(1).max()/rate),4),
                maxWidthMm=round(float(width),4),visibleEnamelMm2=area(tooth&~front),
                visibleTongueMm2=area(tongue&~front))


def window(poses,corner,side,yaw,pitch,rate):
    """Orthographic window immediately medial to each deformed commissure."""
    a,p=np.radians([yaw,pitch])
    normal=np.array([side*np.sin(a)*np.cos(p),np.sin(p),np.cos(a)*np.cos(p)])
    right=np.array([side*np.cos(a),0.,-np.sin(a)])
    basis=np.array([right,-side*np.cross(normal,right),normal])
    fields={}
    for name,(v,t) in poses.items():
        local=(v-corner)@basis.T+[18.,12.,0.]
        points=local*[rate,rate,1.]
        fields[name]=raster(points,t,(36 if yaw<0 else 24)*rate,28*rate)[2]
    return occluders(fields,rate)


def exposed(poses,yaw,pitch,rate):
    """Keep triangle IDs and barycentrics for the visible oral surfaces.

    The region spans both corners in the mouth frame. Include skin and gum
    in the depth test, and leave the groom off for this diagnostic.
    """
    a,b=np.radians([yaw,pitch])
    normal=np.array([np.sin(a)*np.cos(b),np.sin(b),np.cos(a)*np.cos(b)])
    right=np.array([np.cos(a),0.,-np.sin(a)])
    basis=np.array([right,-np.cross(normal,right),normal]).T
    layers={}
    depth=-np.inf
    for name,(v,t) in poses.items():
        points=(v@basis+[36.,18.,0.])*[rate,rate,1.]
        index,bar,z=raster(points,t,72*rate,42*rate)
        depth=np.maximum(depth,z)
        if name in ('Mouth','Tongue','Teeth'):layers[name]=(index,bar,z)
    samples={}
    for name,(index,bar,z) in layers.items():
        front=(z==depth)&(index>=0)
        samples[name]=(index[front],bar[front])
    return basis[:,:2],samples


def steps(previous,current,before,after):
    """Project the movement of the same material points across an interval.

    A point can disappear at the end of the step. Sample both endpoints
    separately, so a rapid withdrawal behind the lips cannot pass unnoticed.
    A hidden surface has no reading. This does not measure optical flow.
    """
    report={}
    for name in before[1]:
        v,t=current[name]
        delta=v-previous[name][0]
        rows=[]
        for plane,samples in (before,after):
            index,bar=samples[name]
            if not len(index):
                rows.append(None)
                continue
            moved=interp(delta,t,index,bar)@plane
            distance=np.linalg.norm(moved,axis=1)
            rows.append(dict(samples=len(index),peakMm=round(float(distance.max()),5),
                             rmsMm=round(float(np.sqrt(np.mean(distance**2))),5)))
        report[name]=rows
    return report


def audit(here,lod,rate=8,hz=30,angles=(0,20),root=ROOT,visible=()):
    meta=json.loads((here/'asset.json').read_text())
    model=here/f'lod{lod}.glb'
    if digest(model)!=meta['resources'][model.name]:raise ValueError('Changed '+model.name)
    profile=meta['oralLight']
    origin=np.asarray(profile['originMeters'])
    unit=meta['pupilSpanMm']/meta['ipd']
    meshes=dict(parse(model,PARTS))
    if set(meshes)!=set(PARTS):raise ValueError('Incomplete oral rig')
    timings=speech(meta['subject'].get('performance')!='quiet',hz,root)
    def pose(w):
        return {name:((v-origin+sum(d[k]*a for k,a in w.items() if k in d and a))*unit,t)
                for name,(v,t,d) in meshes.items()}
    def sample(w):
        poses=pose(w)
        corners,seam=trace(profile,w)
        if seam>.005:raise ValueError('Detached lip corner')
        rows={}
        for sign,center in zip((-1,1),corners):
            for angle in angles:
                rows[f'{sign}/{angle}']=window(poses,center,sign,angle,-3.,rate)
        return poses,rows
    probes={k:sample(w)[1] for k,w in timings['probes'].items()}
    motion=[]
    previous=last=None
    for i,w in enumerate(timings['sweep']):
        positions,rows=sample(w)
        exposure={a:exposed(positions,a,-3.,rate) for a in visible}
        step={}
        if previous is not None:
            for part in ('Mouth','Tongue','Teeth'):
                delta=positions[part][0]-previous[part][0]
                step[part]=round(float(np.linalg.norm(delta,axis=1).max()),5)
        record=dict(frame=i,views=rows,largestStepMm=step)
        if last is not None and visible:
            record['projected']={str(a):steps(previous,positions,last[a],exposure[a]) for a in visible}
        motion.append(record)
        previous=positions
        last=exposure
    def worst(key,fn):
        value,index=max((fn(x),x['frame']) for x in motion)
        return {key:dict(frame=index,value=value)}
    maximum={}
    for part in ('Mouth','Tongue','Teeth'):
        maximum.update(worst(part+'StepMm',lambda r:r['largestStepMm'].get(part,0.)))
        if not visible:continue
        samples=[(q['peakMm'],row['frame'],yaw,i) for row in motion[1:]
                 for yaw,data in row['projected'].items() for i,q in enumerate(data[part]) if q]
        peak=None
        if samples:
            value,frame,yaw,end=max(samples)
            peak=dict(value=value,frame=frame,yaw=int(yaw),sampleAt=('start','end')[end])
        maximum[part+'ProjectedStepMm']=peak
    measures=('wallOverTeethMm2','wallOverTongueMm2','maxWidthMm',
              'wallOverSkinMm2','wallPastContourMm2','wallAcrossRimMm')
    for k in measures:
        maximum.update(worst(k,lambda r:max(view[k] for view in r['views'].values())))
    per_view={view:{k:worst(k,lambda r:r['views'][view][k])[k] for k in measures}
              for view in motion[0]['views']}
    return dict(subject=here.name,glb=digest(model),lod=lod,rate=rate,seconds=timings['seconds'],
                scripts={k:digest(root/'web'/k) for k in ('poses.js','performance.js')},
                byView=per_view,
                requestedHz=hz,angles=list(angles),pitch=-3.,probes=probes,maxima=maximum,motion=motion,
                visibleAngles=list(visible),sampleAt=['start','end'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names',nargs='+')
    parser.add_argument('--assets',type=Path,default=ROOT/'web/public/characters')
    parser.add_argument('--lod',type=int,choices=(0,1,2),default=0)
    parser.add_argument('--hz',type=int,choices=(15,30,60),default=30)
    parser.add_argument('--angles',type=int,nargs='+',default=[0,20],
                        help='Yaw towards (+) or across (-) each corner')
    parser.add_argument('--viewer-root',type=Path,default=ROOT)
    parser.add_argument('--visible',type=int,nargs='+',default=(),
                        help='Also measure screen-plane steps on visible surfaces at these signed yaws')
    parser.add_argument('--out',type=Path,required=True)
    opt=parser.parse_args()
    for name in opt.names:
        report=audit(opt.assets/name,opt.lod,hz=opt.hz,angles=opt.angles,root=opt.viewer_root,
                     visible=opt.visible)
        write(opt.out/f'{name}-lod{opt.lod}.json',report)
        print(name,opt.lod,len(report['motion']),report['maxima'],flush=True)


if __name__=='__main__':main()
