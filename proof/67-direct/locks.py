"""Stationary hair relief from four independent RGB, depth and normal tiles."""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from head import filled
from raster import sample
from base import unit, ramp, normals
from raster import read
from multifit import depth_axis

SIZE=224

def field(folder,key,mask):
    def reduce(k):
        return cv2.resize(read(folder/(key+'-'+k+'.png')),(SIZE,SIZE),interpolation=cv2.INTER_AREA)
    depth=depth_axis(reduce('depth'))
    normal=unit((reduce('normal').astype('f')/127.5-1)*[-1,1,1])
    weight=gaussian_filter(mask.astype(float),4)
    blur=gaussian_filter(depth*mask,4)/np.maximum(weight,.001)
    high=depth-blur
    spread=np.percentile(abs(high[mask]),90)
    # Relative relief only. Background and jumps near an outline are unreliable.
    trust=ramp(.49,.95,weight)
    dz=trust*1.8*np.tanh(high/max(1e-5,spread))
    gx,gy=(normal[:,:,:2]*mask[:,:,None]).transpose(2,0,1)
    div=-np.gradient(gx,axis=1)+np.gradient(gy,axis=0)
    slope=trust*gaussian_filter(div,.85)
    return dz+slope,dict(depthRmsMm=float(np.std(dz[mask])),normalRmsMm=float(np.std(slope[mask])))

def groom(d,v,t,fit,record):
    root=d/'hair'
    parts={}
    chart={}
    for k in ('face','west','back','east'):
        im=read(root/(k+'.png'))
        m=im.min(2)<188
        y,x=np.nonzero(m)
        left,right=np.percentile(x,[.75,99.25])
        top,bottom=np.percentile(y,[.3,99.7])
        chart[k]=(im,m,left,right,top,bottom)
    _,_,l,r,top,bottom=chart['face']
    # The central opening separates an extended hairstyle from a close cut.
    gaps=[]
    for row in chart['face'][1][int(top+.45*(bottom-top)):int(top+.75*(bottom-top)):10]:
        x=np.flatnonzero(row)
        if len(x)>1:
            gaps.append(np.diff(x).max())
    span=fit.cfg.get('pupilSpanMm',62.5)
    width=np.clip((r-l)/max(np.percentile(gaps,70),1)*1.94*span,2.60*span,3.55*span)
    extra=(width-2.36*span)/2
    crown=v[:,1].max()
    peak=crown+np.clip(extra,14,30)
    center_z=(np.percentile(v[:,2],.1)-5)/2
    depth=(abs(v[:,2].min())+16+1.6*extra)
    report=record['hair']={}
    report['envelopeWidthMm']=float(width)
    # Continuous cap with a rear seam. Project the four panels into this
    # chart before moving vertices so adjacent cameras share one surface.
    rx,rz=width/2,depth/2
    long=ramp(2.65,3.35,width/span)
    peak+=7*(1-long)
    def surface(u,w):
        phi=(u-.5)*2*np.pi
        theta=w*2.9
        y=np.where(theta<np.pi/2,peak*np.cos(theta),-(theta-np.pi/2)*span*1.65)
        size=np.sin(np.minimum(theta,np.pi/2))**.81
        size*=1.-(.22-.20*long)*ramp(0,span*1.7,-y)
        x=rx*size*np.sin(phi)
        z=center_z+rz*size*np.cos(phi)
        return x,y,z,phi

    rows,cols=195,432
    yy,xx=np.mgrid[:rows,:cols+1]
    uv=np.stack([xx/cols,yy/(rows-1)],-1)
    x,y,z,phi=surface(uv[:,:,0],uv[:,:,1])
    tex=np.zeros((1536,3072,3),'f')
    total=np.zeros((rows,cols+1),'f')
    delta=np.zeros_like(total)
    support=np.zeros_like(total)
    for k,(rgb,m,l,r,top,bottom) in chart.items():
        side=k in ('east','west')
        sx=(depth if side else width)/(r-l)
        sy=np.clip((peak+span*1.37)/(chart['back'][5]-chart['back'][4]),sx*.84,sx*1.15)
        if k=='face':
            line=np.where(m[:,int((l+r)/2)])[0]
            if len(line):
                sy=np.clip((peak-span*.99)/max(line.max()-top,1),sx*.78,sx*1.18)
        mask=cv2.resize(m.astype('f'),(SIZE,SIZE),interpolation=cv2.INTER_AREA)>.55
        relief,report[k]=field(root,k,mask)
        # Fill sparse locks from the nearest hair texel, never from white.
        clean=filled(rgb,m)
        axis={'face':0,'west':np.pi/2,'back':np.pi,'east':-np.pi/2}[k]
        weight=np.maximum(np.cos(phi-axis),0)**4
        horizontal={'face':x,'west':center_z-z,'back':-x,'east':z-center_z}[k]
        projected=np.stack([(l+r)*.5+horizontal/sx,top+(peak-y)/sy],-1)
        inside=sample(cv2.GaussianBlur(mask.astype('f'),(0,0),1.6),projected*(SIZE/2048))
        inside*=np.all((projected>=0)&(projected<2048),axis=2)
        support+=weight*inside
        total+=weight
        delta+=weight*sample(relief.astype('f'),projected*(SIZE/2048))
        chart_weight=weight*(.035+inside)
        if k=='face':
            acc=np.zeros(tex.shape[:2],'f')
        size=tex.shape[1::-1]
        wt=cv2.resize(chart_weight.astype('f'),size)
        tex+=cv2.remap(clean,cv2.resize(projected.astype('f'),size),None,cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REPLICATE)*wt[:,:,None]
        acc+=wt
    tex=np.clip(tex/np.maximum(.0001,acc[:,:,None]),0,255).astype('uint8')
    mask=(support/total>.36)
    mask[y>peak*.86]=True
    mask[(np.cos(phi)<-.32)&(y>2)]=True
    # Long locks turn toward the cheek and clear the sightline to the nose.
    mask[(np.cos(phi)>.73)&(y<.30*span)&(abs(x)<.93*span)]=False
    if long>0:
        # Keep only contiguous coverage between the nape and each temple.
        # Smooth the angular edge along height to avoid abrupt steps when
        # differently styled views disagree about an opening.
        for region in [np.arange(cols//2),np.arange(cols,cols//2,-1)]:
            reach=np.max(mask[:,region]*np.arange(len(region)),axis=1)
            smooth=gaussian_filter(reach.astype(float),4)
            lower=ramp(peak*.65,peak*.25,y[:,0])*ramp(-span*1.55,-span*.95,y[:,0])
            limit=reach+(smooth-reach)*lower
            arc=np.arange(len(region))[None,:]
            mask[:,region]&=arc<=limit[:,None]
            # Narrow a free lock near its end rather than filling across a gap.
            mask[:,region]|=(arc<limit[:,None])&(arc>limit[:,None]-3)&(reach[:,None]>cols*.29)&(lower[:,None]>.6)
    mask[:,-1]=mask[:,0]
    # Remove tiny isolated islands and close holes above the temples.
    mask=cv2.morphologyEx(mask.astype('uint8'),cv2.MORPH_CLOSE,np.ones((7,7),'uint8'))
    _,label,stats,_=cv2.connectedComponentsWithStats(mask)
    mask=label==1+stats[1:,4].argmax()
    edge=cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,5)
    inset=(1-ramp(0.,8.,edge))*(7.+6.*long)
    inset+=long*(1-ramp(0.,22.,edge))*ramp(.3,.9,np.cos(phi))*9
    shift=gaussian_filter(delta/total,.85)*2.1-inset
    shift*=ramp(peak,peak-11,y)
    x+=np.sin(phi)*shift
    z+=np.cos(phi)*shift
    z-=long*ramp(56.,-18.,y)*ramp(-30.,-2.,z)*25
    # Thin the hem by returning the boundary to the head, and smooth its
    # stair steps without diffusing detail across open patches.
    x*=1.-.15*long*ramp(22.,-18.,y)*ramp(-58.,-10.,z)
    # Round off the broad outer arc of fuller cuts with a taper as the
    # volume approaches the nape, then keep the cap seam on the rear.
    x*=1.-.10*long*ramp(18.,-85.,y)
    z+=long*ramp(-95,-165,z)*ramp(16,-70,y)*14
    vtx=np.stack([x,y,z],axis=2).reshape(-1,3)
    idx=np.arange(mask.size).reshape(mask.shape)[:-1,:-1].ravel()
    tri=np.vstack([np.c_[idx,idx+cols+1,idx+1],np.c_[idx+1,idx+cols+1,idx+cols+2]])
    tri=tri[mask.ravel()[tri].all(1)&(np.ptp(vtx[tri,0],axis=1)+np.ptp(vtx[tri,2],axis=1)>0)]
    tri=tri[np.linalg.norm(np.cross(vtx[tri[:,1]]-vtx[tri[:,0]],vtx[tri[:,2]]-vtx[tri[:,0]]),axis=1)>.0001]
    keep,tri=np.unique(tri,return_inverse=True)
    tri=tri.reshape(-1,3)
    verts=vtx[keep]
    # Increasing chart V runs downward. Reverse winding toward the viewer.
    tri=tri[:,::-1]
    from conform import neighbor
    W=neighbor(len(verts),tri)
    blend=ramp(5.,1.,edge.ravel()[keep])*.70
    for _ in range(5):
        verts+=(W@verts-verts)*blend[:,None]
    n=normals(verts,tri)
    parts['Hair']=(verts,tri,n,uv.reshape(-1,2)[keep],tex)
    return parts
