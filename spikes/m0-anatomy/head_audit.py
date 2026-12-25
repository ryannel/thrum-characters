"""Independent per-frame engineering and optical witnesses on reopened Blender studies."""
import argparse
import time
import bpy  # noqa: F401
from mathutils.bvhtree import BVHTree
import numpy as np
import clay
from playback import Playback
from study import CANDIDATES, CLOCK, aggregate, dump, reports, rigid
from trial import ACTORS


def overlap_length(a,b):
    """Length of the common line segment on two non-coplanar triangles in mm."""
    def plane(x,y):
        n=np.cross(x[:,1]-x[:,0],x[:,2]-x[:,0])
        n/=np.linalg.norm(n,axis=1)[:,None]
        d=np.einsum('ijk,ik->ij',y-x[:,:1],n)
        return n,d
    na,db=plane(a,b)
    nb,da=plane(b,a)
    axis=np.cross(na,nb)
    axis/=np.maximum(1e-14,np.linalg.norm(axis,axis=1))[:,None]
    def clip(x,d):
        u=np.einsum('ijk,ik->ij',x-a[:,:1],axis)
        v=np.roll(u,-1,1)
        e=np.roll(d,-1,1)
        active=(d*e<=0)&(d!=e)
        hits=u+(v-u)*d/np.where(active,d-e,1.)
        return np.where(active,hits,np.inf).min(1),np.where(active,hits,-np.inf).max(1)
    alo,ahi=clip(a,da)
    blo,bhi=clip(b,db)
    return np.maximum(0,np.minimum(ahi,bhi)-np.maximum(alo,blo))


def crossings(pos,parts,point_contacts=None):
    """BVH intersections. Count strict two-sided transversals, not mere contact.

    A pair must straddle both planes at least 0.5 micrometre each way and
    intersect over 1 micrometre. Otherwise a single coincident split point
    produces false positives on float32 round trips. This excludes coplanar
    overlap and tangency and is no volumetric clearance proof.
    Attached enamel/gingiva are expected to overlap and are not cross-tested.
    """
    trees={k:BVHTree.FromPolygons(p,parts[k][1],all_triangles=True) for k,p in pos.items()}
    def test(k,l):
        pairs=np.asarray(trees[k].overlap(trees[l]),int).reshape(-1,2)
        if k==l:
            pairs=pairs[pairs[:,0]<pairs[:,1]]
        if not len(pairs):return pairs
        i,j=parts[k][1][pairs[:,0]],parts[l][1][pairs[:,1]]
        if k==l:
            keep=(i[:,:,None]!=j[:,None,:]).all((1,2))
            pairs,i,j=pairs[keep],i[keep],j[keep]
        def straddles(a,b):
            normal=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0])
            eps=np.linalg.norm(normal,axis=1)*.0005
            d=np.einsum('ijk,ik->ij',b-a[:,:1],normal)
            return (d.max(1)>eps)&(d.min(1)<-eps)
        a,b=pos[k][i].astype(float),pos[l][j].astype(float)
        keep=straddles(a,b)&straddles(b,a)
        if not keep.any():return pairs[keep]
        length=overlap_length(a[keep],b[keep])
        if point_contacts is not None and (length<=.001).any():
            point_contacts[k+' / '+l]=int((length<=.001).sum())
        return pairs[keep][length>.001]
    out={}
    for k in ('Body','OralFloor','Tongue'):
        if k in pos:
            out[k+' self']=test(k,k)
    for k in ('UpperTeeth','LowerTeeth','EyeLeft','EyeRight','UpperGums','LowerGums','OralFloor','Tongue'):
        if k in pos:
            out[k+' vs Body']=test(k,'Body')
    for k,l in [('UpperTeeth','LowerTeeth'),('UpperTeeth','Tongue'),('LowerTeeth','Tongue'),
                ('UpperGums','Tongue'),('LowerGums','Tongue'),('OralFloor','Tongue')]:
        if k in pos:out[k+' vs '+l]=test(k,l)
    return {k:v for k,v in out.items() if len(v)},trees


def gap(a,b,trees,k,l):
    # Bidirectional vertex-to-triangle clearance is an upper bound on the
    # surface minimum. Report it as such. Edges can meet before either vertex.
    d1=min(trees[k].find_nearest(x)[-1] for x in b)
    d2=min(trees[l].find_nearest(x)[-1] for x in a)
    return min(d1,d2)


def optical(stream,f):
    data=stream.scene(f)
    measures={}
    for camera,(az,el) in clay.CAMERAS.items():
        row={}
        for tag,w,h,ctr in [('mouth',760,480,stream.landmarks['stomion']+[0,0,-6]),
                           ('lids',1340,390,[0,0,0])]:
            im,ids,_,_=clay.render(data,az,el,w=w,h=h,span=w/10,center=ctr,ids=True,samples=2)
            names=[k for k in stream.keys if k!='Body' and k.startswith('Eye')==(tag=='lids')]
            row[tag]={k:int((ids==stream.index[k]).sum()) for k in names}
        measures[camera]=row
    return measures


def run(candidate,actor):
    stream=Playback(candidate,actor)
    rows=[]
    physics=[]
    optics={}
    start=time.monotonic()
    acceleration=[]
    for f,meta in enumerate(stream.frames):
        c=meta['score']
        pos=stream.pos(f)
        for g in reports(stream.parts,stream.groups,pos,'blender-evaluated',rigid(c)):
            rows.append(dict(frame=f,**g))
        contacts={}
        hits,bvhs=crossings(pos,stream.parts,contacts)
        witness=dict(frame=f,strict_triangle_pairs={k:len(v) for k,v in hits.items()},point_contacts=contacts)
        if 'Body self' in hits:
            faces=hits['Body self']
            xyz=pos['Body'][stream.parts['Body'][1][faces]].mean((1,2))
            near=np.linalg.norm(xyz-stream.landmarks['stomion'],axis=1)<50
            witness['self_lip_pairs']=int(near.sum())
            witness['self_other_pairs']=int((~near).sum())
        if f==0 or meta['t'] in (0.,.5,1.):
            optics[f]=optical(stream,f)
            witness['globe_min_mm']={k:bvhs['Body'].find_nearest(eye)[-1]-12 for k,eye in stream.eyes.items()}
            if c['ff']>.99999:
                origin=stream.landmarks['stomion']
                def front(k):
                    x,y,z=(pos[k]-origin).T
                    return pos[k][(abs(x)<11)&(abs(z)<12)&(y<25)]
                witness['ff_upper_bound_mm']=gap(front('Body'),front('UpperTeeth'),bvhs,'Body','UpperTeeth')
        if meta['transition'] and 0.<meta['t']<1.:
            v=pos['Body']
            accel=stream.data['Body'][f-1]+stream.data['Body'][f+1]-2*v
            idx=int(np.linalg.norm(accel,axis=1).argmax())
            acceleration.append(dict(frame=f,vertex=idx,peak_mm_per_frame2=np.linalg.norm(accel[idx])))
        physics.append(witness)
        if meta['t']==1.:
            print(stream.folder.name,meta['transition'],round(time.monotonic()-start,1),'s',flush=True)
    stats=aggregate(rows)
    region={tag:aggregate([r for r in rows if r['region']==tag]) for tag in sorted({r['region'] for r in rows})}
    by_take=[aggregate([r for r in rows if i<=r['frame']<=j]) for i,j in CLOCK]
    peak=lambda key:max((m[key] or 0.) for m in stream.frames)
    motion=dict(rigid_peak_mm=peak('rigid_mm'),paired_edge_peak_mm=peak('wet_match_mm'),
                cut_edge_peak_mm=peak('seam_mm') if stream.info['seams'] else None,
                peak_second_difference=max(acceleration,key=lambda x:x['peak_mm_per_frame2']),
                reload_peak_mm=max(m['blender']['peak_mm'] for m in stream.frames),
                reload_worst_frame_p99_mm=max(m['blender']['p99_mm'] for m in stream.frames))
    summary={tag:sum(tag in r['strict_triangle_pairs'] for r in physics)
               for tag in sorted({tag for r in physics for tag in r['strict_triangle_pairs']})}
    dump(stream.folder/'audit.json',dict(all=stats,by_region=region,by_take=by_take,
         mechanical=motion,frames_with_crossings=summary,optical_10px_per_mm=optics))
    dump(stream.folder/'gates.json',rows)
    dump(stream.folder/'contact.json',dict(frames=physics,second_difference=acceleration))
    print(stream.folder.name,stats,summary,motion,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('candidate',choices=CANDIDATES)
    p.add_argument('actor',choices=ACTORS)
    a=p.parse_args()
    run(a.candidate,a.actor)

