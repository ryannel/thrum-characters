"""Compare the lighting across the moving lower lip and inner cheek.

Use identical heads and controls and render each material ID independently
from the posed triangles. A lip join is distinct from a sightline past the
edge of the fold to the distant tongue. Neither is a photographic target.
"""
import argparse,json
from pathlib import Path
import cv2
import numpy as np
from check_corner_light import ROOT,LUMA,trace,raster,parse,parts,read
from capture_set import digest,roster
from workflow import write


def project(record,profile,meshes,controls,yaw):
    # Same orthographic convention as mouth_sequence. Positions here are
    # computed independently of any of the viewer lighting calculations.
    cam=record['camera']
    w,h=record['width'],record['height']
    mm=cam['heightMm']/h
    if not 0.<mm<=.2:raise ValueError('Use at least five samples per mm')
    scale=cam['pupilSpanMm']/profile['ipd']
    target=np.asarray(profile['eye'])+np.array(cam['targetMm'])/scale
    a=np.radians(yaw)
    c,s=np.cos(a),np.sin(a)
    basis=np.array([[c,0,s],[0,-1.,0.],[-s,0,c]])
    light=profile['oralLight']
    origin=np.asarray(light['originMeters'])
    ends=origin+trace(light,controls)[0]/light['unit']
    ids=np.zeros((h,w),'B')
    depth=np.full((h,w),-10000.,'f')
    for i,name in enumerate(parts,1):
        v,t,d=meshes[name]
        p=v+sum(weight*d[k] for k,weight in controls.items() if weight and k in d)
        # The CPU raster samples integers. WebGL samples pixel centres.
        q=(p-target)@basis*[scale/mm,scale/mm,scale]+[(w-1)/2,(h-1)/2,0.]
        z=raster(q,t,w,h)[2]
        front=z>depth
        ids[front]=i
        depth[front]=z[front]
    # Restrict the sample to the first 12 mm below each commissure.
    # Split by the actual point on the moving cheek, even in profile.
    y,x=np.nonzero(ids==parts.index('Mouth')+1)
    p=np.stack([(x+.5-w/2)*mm,(y+.5-h/2)*mm,depth[y,x]],1)@basis.T/scale+target
    right=p[:,0]>origin[0]
    dist=(p-ends[right.astype(int)])*scale
    valid=(dist[:,1]<=0.)&(np.linalg.norm(dist,axis=1)<12.)
    side=np.zeros_like(ids,'b')
    side[y[valid],x[valid]]=np.where(right[valid],1,-1)
    return ids,side,depth,mm


def edges(ids,side,depth,mm,first,second,tag,other):
    """Sample both sides of each material boundary at a physical offset.

    Skip corners too narrow to see both materials clearly. Counting on
    two axes can weight a sloped edge more than an axis-aligned one.
    """
    wall=parts.index('Mouth')+1
    adjacent=parts.index(other)+1
    y,x=np.nonzero((side==tag)&(ids==wall))
    r=max(1,round(.2/mm-.5))
    pairs=[]
    for dy,dx in ((0,1),(0,-1),(1,0),(-1,0)):
        i,j=y-r*dy,x-r*dx
        u,v=y+(r+1)*dy,x+(r+1)*dx
        valid=(np.minimum(i,u)>=0)&(np.maximum(i,u)<ids.shape[0])
        valid&=(np.minimum(j,v)>=0)&(np.maximum(j,v)<ids.shape[1])
        q=np.flatnonzero(valid)
        if not len(q):continue
        for offset in range(r+1):
            q=q[(ids[y[q]-offset*dy,x[q]-offset*dx]==wall)&
                (ids[y[q]+(offset+1)*dy,x[q]+(offset+1)*dx]==adjacent)]
        if len(q):
            delta=[np.abs(l[i[q],j[q]]-l[u[q],v[q]]) for l in (first,second)]
            separation=np.abs(depth[y[q],x[q]]-depth[y[q]+dy,x[q]+dx])
            pairs.append(np.column_stack([*delta,separation]))
    if not pairs:return
    data=np.concatenate(pairs)
    def row(x):return dict(mean=round(float(x.mean()),3),p90=round(float(np.percentile(x,90)),3),
                           peak=round(float(x.max()),3))
    return dict(samples=len(data),before=row(data[:,0]),after=row(data[:,1]),
                medianDepthStepMm=round(float(np.median(data[:,2])),3))


def paired(first,second,name,head):
    keys=('subject','mesh','lighting','mode','width','height','camera')
    if any(first[k]!=second[k] for k in keys):raise ValueError('Unmatched head, lighting or camera')
    if first['subject']!=name or first['mesh']!=head or first['mode']!='Beauty':
        raise ValueError('Expected the same lit head in both captures')
    for key,pose in second['poses'].items():
        ref=first['poses'][key]
        if any(ref[k]!=pose[k] for k in ('controls','source')):raise ValueError('Different pose')
        def by_angle(entry):
            d={f['yaw']:f for f in entry['frames']}
            if len(d)!=len(entry['frames']) or not d:raise ValueError('Ambiguous angles')
            return d
        earlier=by_angle(ref)
        for yaw,frame in by_angle(pose).items():
            if yaw not in earlier:raise ValueError('Missing earlier angle')
            yield key,yaw,earlier[yaw],frame


def pixels(folder,frame,size):
    path=folder/frame['file']
    if path.name!=frame['file'] or frame['sha256']!=digest(path):raise ValueError('Changed image')
    rgb=read(path)
    if rgb.shape!=(*size,3):raise ValueError('Mismatched dimensions')
    return rgb


def interior(ids,delta,mm):
    """Keep subpixel coverage of a neighbouring surface out of the control."""
    radius=max(1,int(np.ceil(.3/mm)))
    kernel=np.ones((2*radius+1,)*2,'B')
    controls={}
    for name in ('Teeth','Gingiva','Tongue'):
        mask=cv2.erode((ids==parts.index(name)+1).astype('B'),kernel)>0
        controls[name]=dict(samples=int(mask.sum()),overTwo=int(((delta>2)&mask).sum()),
                            peak=int(delta[mask].max()) if mask.any() else None)
    return controls


def audit(name,folders,base):
    files=[f/(name+'.json') for f in folders]
    first,second=[json.loads(path.read_text()) for path in files]
    home=base/name
    profile=json.loads((home/'asset.json').read_text())
    head=home/'lod0.glb'
    pairs=list(paired(first,second,name,digest(head)))
    if not pairs:raise ValueError('No paired frames')
    meshes=dict(parse(head,parts))
    out=[]
    for key,yaw,a,b in pairs:
        pose=second['poses'][key]
        earlier,later=[pixels(f,p,(second['height'],second['width'])) for f,p in zip(folders,(a,b))]
        changed=np.max(np.abs(later.astype(np.int16)-earlier),axis=2)
        item=dict(pose=key,source=pose['source'],yaw=yaw,frames=[a['sha256'],b['sha256']],
                  changed=int((changed>0).sum()),overTwo=int((changed>2).sum()),peak=int(changed.max()))
        out.append(item)
        if not item['changed']:continue
        ids,side,depth,mm=project(second,profile,meshes,pose['controls'],yaw)
        item['changesBySurface']={n:int(((ids==i)&(changed>2)).sum()) for i,n in enumerate(['background',*parts])}
        item['interior']=interior(ids,changed,mm)
        luma=[p.astype('f')@LUMA for p in (earlier,later)]
        for s in (-1,1):
            tag=('left' if s<0 else 'right') if yaw==0 else ('near' if s*yaw>0 else 'far')
            item[tag]={n:edges(ids,side,depth,mm,*luma,s,n) for n in ('Face','Tongue')}
    return dict(subject=name,mesh=second['mesh'],sequences=[digest(p) for p in files],views=out)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('names',nargs='+')
    a.add_argument('--pair',nargs=2,type=Path,required=True)
    a.add_argument('--assets',type=Path,default=ROOT/'web/public/characters')
    a.add_argument('--out',type=Path,required=True)
    o=a.parse_args()
    people={}
    for n in roster(o.names):
        results=people[n]=audit(n,o.pair,o.assets)
        print(n,len(results['views']),'paired views',sum(v['changed']>0 for v in results['views']),'changed')
    write(o.out,dict(units='Absolute sRGB luma step in code values across material boundaries at about 0.2 mm on either side. Depth in model mm. Only changed frames are projected. Missing edges are unscored. Interior controls exclude 0.3 mm on every side of the projected material.',people=people))
