"""One neutral HM08 reconstruction. Units are model millimetres, relative to the eyes."""
from pathlib import Path
import sys
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.csgraph import connected_components
from scipy import sparse
from capture import HERE, ROOT
sys.path.insert(0,str(HERE.parent/'66-template-fit'))
from probe import anchored, relief, along, outline, sheet
from base import T, obj, subset, catmull, triangles, normals, ramp, unit
from conform import islands, landmarks, camera, fold_ear, pinna, neighbor
from raster import read, raster, sample, interp

def foreground(rgb):
    mask = (rgb.min(-1)<220).astype('uint8')
    _,labels,stats,_=cv2.connectedComponentsWithStats(mask)
    return labels==1+stats[1:,4].argmax()

def filled(rgb,m):
    """Replicate the nearest reliable edge colour into empty background."""
    clean=cv2.erode(m.astype('uint8'),np.ones((11,11),'uint8'))>0
    _,labels=cv2.distanceTransformWithLabels((~clean).astype('uint8'),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    return rgb[clean][labels-1]

def bounds(m):
    return np.argmax(m,1),m.shape[1]-1-np.argmax(m[:,::-1],1)

def cross(v,t):
    a,b,c=v[t].transpose(1,0,2)
    return np.cross(b-a,c-a)

def seal(v,s):
    # The preview has closed lips and stationary eyes. Fill open rims before baking.
    f,ft,tag=islands()
    ids,tex,q,qt=subset(f,ft,tag==0)
    assert np.array_equal(s.ids,ids)
    U,qt=catmull(len(tex),qt,False)
    uv=U@obj(T/'base.obj')[1][tex]
    uv=(uv-uv.min(0))/np.ptp(uv,axis=0)*.982+.009
    tri,ti=s.tri,triangles(qt)
    a=np.stack([tri,np.roll(tri,-1,1)],-1).reshape(-1,2)
    at=np.stack([ti,np.roll(ti,-1,1)],-1).reshape(-1,2)
    _,ix,count=np.unique(np.sort(a,axis=1),axis=0,return_index=True,return_counts=True)
    b=ix[count==1]
    _,comp=connected_components(sparse.coo_matrix((np.ones(len(b)),a[b].T),shape=(len(v),len(v))),directed=False)
    for k in np.unique(comp[a[b,0]]):
        sel=b[comp[a[b,0]]==k]
        ring=a[sel,0]
        if len(np.unique(at[sel]))>len(sel):
            neck=a[sel]
            continue
        center=v[ring].mean(0)
        if center[1]>-25:
            center[2]+=2.2
        tri=np.vstack([tri,np.c_[a[sel,::-1],np.full(len(sel),len(v))]])
        ti=np.vstack([ti,np.c_[at[sel,::-1],np.full(len(sel),len(uv))]])
        v=np.vstack([v,center])
        uv=np.vstack([uv,uv[at[sel,0]].mean(0)])
    # Continue the open neck edge to a level portrait cut. Give this band its
    # own UV strip, independent of the ear and facial charts.
    uv[:,0]*=.90
    links=dict(neck)
    ordered=[neck[0,0]]
    for _ in range(len(links)):
        ordered.append(links[ordered[-1]])
    ring=np.array(ordered[:-1])
    pos=v[ring]
    prev=ring
    end=v[s.local[747],1]-46
    for layer,w in enumerate(np.linspace(0,1,13)):
        texids=np.arange(len(ring)+1)+len(uv)
        uv=np.vstack([uv,np.c_[np.full(len(ring)+1,.91+.08*w),np.linspace(.01,.99,len(ring)+1)]])
        if layer:
            more=pos.copy()
            more[:,1]+=w*(end-pos[:,1])
            more[:,0]*=1-.08*np.sin(w*np.pi)
            more[:,2]+=w*(.08*(-90-pos[:,2])-6)
            new=np.arange(len(ring))+len(v)
            v=np.vstack([v,more])
            tri=np.vstack([tri,np.c_[np.roll(prev,-1),prev,new],np.c_[np.roll(prev,-1),new,np.roll(new,-1)]])
            ti=np.vstack([ti,np.c_[prevtex[1:],prevtex[:-1],texids[:-1]],np.c_[prevtex[1:],texids[:-1],texids[1:]]])
            prev=new
        prevtex=texids
    return v,tri,uv,ti

def solve(d):
    fit,span=anchored(d)
    fold_ear(fit.v,fit.cfg["age"])
    pinna(fit,neighbor(len(fit.v),islands()[0]))
    s,basis,systems,diagnostics=relief(fit,span)
    xyz=(s.v-[0,fit.eye_y,fit.eye_z])*100.
    # Average the two front edges of the original profiles. Do not treat them
    # as two independent measurements. Bound the contribution of dark facial hair.
    chin=(fit.pts[152,1]-fit.center[1])*100/fit.scale
    rows=np.arange(-.65*span,.9*chin,1.)
    edges=np.c_[s.tri.ravel(),np.roll(s.tri,1,1).ravel()]
    line=outline(xyz,edges,-rows)
    base=along(xyz[:,2],line)
    B=along(s.stencil@basis,line)
    west,east=[sheet(d,k,rows,span) for k in ('west','east')]
    target=((west-west.mean())+(east-east.mean()))*.5
    diff=target-(base-base.mean())
    portrait=read(d/'front.png')
    px=fit.scale/100
    y=np.rint(fit.center[1]+rows*px).astype(int)
    x=round(fit.center[0])
    band=portrait[y,x-int(15*px):x+int(15*px)].mean((1,2))
    weight=1.-.86*ramp(.69,.33,band/np.median(band[rows<0]))*ramp(25.,45.,rows)
    lhs=np.eye(basis.shape[1])*.05
    rhs=np.zeros(len(lhs))
    for k,scale in [('depth',1.),('normals',.55),('profiles',2.)]:
        terms=systems[k] if k!='profiles' else [((B-B.mean(0))*weight[:,None],diff*weight)]
        if not terms:
            raise ValueError('Missing usable '+k)
        for A,b in terms:
            lhs+=scale*A.T@A
            rhs+=scale*A.T@b
    move=s.stencil@(basis@np.linalg.solve(lhs,rhs))
    xyz[:,2]+=move
    diagnostics['reliefPeakMm']=float(np.max(abs(move)))
    mask=read(d/'mask.png').max(-1)>160
    crown=(fit.center[1]-np.nonzero(mask)[0].min())/px
    xyz[:,1]+=(crown-xyz[:,1].max())*ramp(12,xyz[:,1].max(),xyz[:,1])
    # Register broad head width to the frontal skin silhouette, with a smooth
    # transition to the fixed inner face. Avoid making ear projection into jaw width.
    pos=xyz*[px,-px,1]+[*fit.center,0]
    projected=raster(pos,s.tri,2048)[0]>=0
    for side,(goal,actual) in zip((-1,1),zip(bounds(mask),bounds(projected))):
        good=mask.any(1)&projected.any(1)
        delta=gaussian_filter1d(np.where(good,np.clip((goal-actual)/px,-9,9),0),16*px)
        xyz[:,0]+=np.interp(pos[:,1],np.arange(len(delta)),delta)*ramp(30,69,side*xyz[:,0])*.65
    sheet_center,sheet_px=camera(landmarks(d,'face'),span)
    profile=foreground(read(d/'direct-fields/east.png'))
    lo,hi=bounds(profile)
    top=np.flatnonzero(profile.any(1))[0]
    # The profile supplies the skull length. Keep anterior relief independent.
    length=np.percentile((hi-lo)[top:round(sheet_center[1]+.65*span*sheet_px)],98)/sheet_px
    xyz[:,2]+=(xyz[:,2].max()-length-xyz[:,2].min())*ramp(-30,xyz[:,2].min(),xyz[:,2])
    diagnostics['crownMm']=float(crown)
    diagnostics['lengthMm']=float(length)
    v,t,uv,ti=seal(xyz,s)
    return v,t,uv,ti,fit,diagnostics

def bake(d,v,t,uv,ti,fit):
    h,w=3072,1664
    q,b,_=raster(np.c_[uv*[w,h],np.ones(len(uv))],ti,w,h)
    atlas=np.zeros((h,w,3),'uint8')
    vn=normals(v,t)
    span=fit.cfg.get('pupilSpanMm',62.5)
    fp=fit.scale/100
    center,px=camera(landmarks(d,'face'),span)
    images=[]
    for i,k in enumerate(('front','east','back','west')):
        if not i:
            rgb=read(d/'front.png')
            mask=read(d/'mask.png').max(-1)>150
            images.append(filled(rgb,mask))
            continue
        rgb=read(d/'direct-fields'/(k+'.png'))
        m=foreground(rgb)
        if k=='west':
            rgb,m=rgb[:,::-1].copy(),m[:,::-1].copy()
        # Align the front of the ear and the temple by the observed head length.
        y0=np.flatnonzero(m.any(1))[0]
        side=filled(rgb,m)
        lo,hi=bounds(m)
        mid=int(center[1])
        depth=np.median(lo[mid-110:mid+110])-v[:,2].min()*px
        if k=='back':
            depth=np.median((lo+hi)[mid-110:mid+110])*.5
        images.append((side,depth,y0))
    for start in range(0,h,100):
        tiles=q[start:start+100]
        ok=tiles>=0
        if not ok.any():continue
        p=interp(v,t,tiles[ok],b[start:start+100][ok])
        x,y,z=p.T
        front=sample(images[0],p[:,:2]*[fp,-fp]+fit.center).astype('f')
        other=[]
        for i,(rgb,c,top) in enumerate(images[1:]):
            # Gradually compress the lower strip to the observed neck length.
            yp=top+(v[:,1].max()-y)*px
            yp-=ramp(-92,-158,y)*np.maximum(0,top+(v[:,1].max()-v[:,1].min())*px-1780)
            xp=c+(-x if i==1 else z)*px
            view=sample(rgb,np.c_[xp,yp]).astype('f')
            if i!=1:
                ear=ramp(58,74,abs(x))*ramp(-55,-80,z)*ramp(-130,-109,z)
                face_normal=unit(interp(vn,t,tiles[ok],b[start:start+100][ok]))
                soften=ear*ramp(.68,.18,abs(face_normal[:,0]))
                skin=sample(rgb,np.c_[xp-26*px,yp]).astype('f')
                view+=.8*soften[:,None]*(skin-view)
            other.append(view)
        side=other[0]+ramp(-24,24,x)[:,None]*(other[2]-other[0])
        rear=other[1]
        # Never project a second copy of the eyes or mouth onto the temples.
        lateral=ramp(39,59,abs(x))*ramp(-6,-34,z)
        anterior=ramp(-46,-17,z)*(1-lateral)
        posterior=ramp(-104,-155,z)
        rgb=side*(1-posterior[:,None])+rear*posterior[:,None]
        atlas[start:start+100][ok]=front*anterior[:,None]+rgb*(1-anterior[:,None])
    valid=(q>=0).astype('uint8')
    for _ in range(10):
        more=cv2.dilate(valid,None)
        atlas=np.where(valid[...,None]>0,atlas,cv2.dilate(atlas,None))
        valid=more
    # Closed eye and lip rims occupy very little native UV space. Keep the
    # original frontal sampling density on this continuously visible region.
    mid=v[t].mean(axis=1)
    direct=(abs(mid[:,0])<50)&(mid[:,1]<30)&(mid[:,1]>-90)&(mid[:,2]>-25)
    ids,faces=np.unique(t[direct],return_inverse=True)
    close=(v[ids,:2]*[fp,-fp]+fit.center+.5)/2048
    detail=(v[ids],faces.reshape(-1,3),vn[ids],close,images[0])
    pairs,idx=np.unique(np.c_[t[~direct].ravel(),ti[~direct].ravel()],axis=0,return_inverse=True)
    ii,jj=pairs.T
    return (v[ii],idx.reshape(-1,3),vn[ii],uv[jj],atlas),detail
