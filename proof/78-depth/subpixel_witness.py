"""Reproduce the two bad scan directions from a tiny world-space mesh."""
from common import np,HERE,ROOT,CACHE,read,sha,save
from depth import scanline,occlusion
from depth.rays import digest
from free import problem
from clay.verify import Rig
from clay.depth_fit import Recipe
from render import page,export,label,ImageDraw,TEXT,MINT,FIRE,GOLD,SKY,DIM
from segment_check import interval,envelope

CONTROL=HERE/'control'
X,Y=132,280
SELECTION=np.s_[Y-1:Y+2,X-1:X+2]


def case():
    body,v,t,obs,maps,target,pick=problem()
    o=obs[0]
    assert o.name=='front'
    limits=read(CONTROL/'free-precision.json')
    assert limits['source']['goal']==digest(target)
    result=dict(source=sha(CONTROL/'free-precision.json'),code=sha(HERE/'subpixel_witness.py'),
         detector=sha(ROOT/'pipeline/depth/scanline.py'),x=X,y=Y,camera=o.camera.record(),
         tolerance=limits['precision'][o.name]['tolerance'],cases={})
    edges=None
    for name,file,record in [('integer','crossings-control.glb','crossings.json'),('sensor',None,None),
                             ('fractional','scanline-control.glb','scanline.json')]:
        if file:
            assert sha(CACHE/file)==read(CONTROL/record)['sha256']
        p=Rig(CACHE/file).parts['Skin'][0] if file else target
        h,_,z=o.render(p,t)
        projected=o.camera.project(p).astype('f')
        if name=='integer':
            assert np.unravel_index(abs(np.where(o.valid,z-o.z,0.)).argmax(),z.shape)==(Y,X)
            witness=[]
            for y,x,axis,sign,delta,quality in occlusion.transitions(o,h,z,Recipe().rejection*62.5):
                a=np.c_[x,y]
                b=a+np.eye(2,dtype=int)[axis]*sign[:,None]
                rim=scanline.locate(projected,t,scanline.adjacency(t),a,b,h[y,x],h[b[:,1],b[:,0]])
                for j,i in enumerate(rim.index):
                    if tuple(b[i])!=(X,Y):
                        continue
                    edge=np.sort(rim.edge[j])
                    if edges is None:
                        edges=edge
                    assert np.array_equal(edges,edge)
                    witness.append(dict(near=a[i],far=b[i],axis=axis,delta=delta[i],
                         alpha=rim.alpha[j],remainingPx=rim.distance(delta)[j],
                         weight=quality[i],edge=edge,cos=rim.cosine[j]))
            assert len(witness)==2
            result['scans']=witness
        verts=projected[t,:2]
        include=((verts.max(axis=1)>=[X-1,Y-1])&(verts.min(axis=1)<=[X+1,Y+1])).all(axis=1)
        ids,local=np.unique(t[include],return_inverse=True)
        coord=projected[edges].astype(float)
        u,w=coord[:,:2]
        x0=u[0]+(Y-u[1])*(w[0]-u[0])/(w[1]-u[1])
        y0=u[1]+(X-u[0])*(w[1]-u[1])/(w[0]-u[0])
        entry=dict(glb=sha(CACHE/file) if file else None,vertices=p[ids],faces=local.reshape(-1,3),
            vertexIDs=ids,originalIDs=np.where(include)[0],depth=z[SELECTION],hit=h[SELECTION],
            offsetPx=[x0-X,y0-Y],edge=coord)
        # A first fold can reveal a sliver of a second sheet before the
        # whole foreground ends. Measure the envelope at all crossings.
        original=entry['originalIDs']
        entry['envelopes']=[]
        entry['limitsPx']=[]
        for axis in (0,1):
            step=np.eye(2)[axis]
            row=envelope(interval(projected[ids],entry['faces'],np.array([X,Y])+step,np.array([X,Y])-step))
            profile=[dict(face=int(original[r['face']]),start=1.-2.*r['a'],end=1.-2.*r['b'],
                          z0=r['z0'],z1=r['z1']) for r in row]
            entry['envelopes'].append(profile)
            exposed,=[r for r in profile if r['face']==30042]
            entry['limitsPx'].append([exposed['end'],exposed['start']])
            assert abs(exposed['start']-entry['offsetPx'][axis])<1.e-9
            assert (exposed['end']<0.<exposed['start'])==(name!='integer')
        result['cases'][name]=entry
        print(name,len(ids),'vertices',len(entry['faces']),'faces',h[Y,X],'depth',float(z[Y,X]),
              'offset x/y',x0-X,y0-Y,flush=True)
    save(CONTROL/'scan-witness.json',result)
    return result


def plate(doc):
    im=page(1610,1080,'Clean control    /    saved sensor coordinates',
        'Two folds inside one pixel',
        'A thin exposed triangle determines which surface the centre ray sees. All nine numbers are first hits in model mm.')
    draw=ImageDraw.Draw(im)
    keys=[('sensor','Known surface',MINT),('integer','Whole-pixel steps',FIRE),
          ('fractional','Fractional steps',GOLD)]
    for i,(tag,title,col) in enumerate(keys):
        left=42+528*i
        row=doc['cases'][tag]
        label(im,(left,174),title,25,col,'bold')
        for u in range(3):
            label(im,(left+122+u*137,235),str(X+u-1),18,DIM,'mono','mm')
        for j in range(3):
            y=260+j*76
            label(im,(left+12,y+34),str(Y+j-1),18,DIM,'mono','mm')
            for k in range(3):
                x=left+55+k*137
                central=k==1 and j==1
                val=row['depth'][j,k]
                fill=(37,65,68) if val>0 else (39,47,56)
                draw.rounded_rectangle((x,y,x+133,y+72),5,fill=fill,outline=col if central else fill,width=3)
                label(im,(x+66,y+35),f'{val:+.5f}',22,col if central else TEXT,'mono','mm')
        label(im,(left,516),'Triangle '+str(row['hit'][1,1]),21,col,'bold')
        err=abs(float(row['depth'][1,1]-doc['cases']['sensor']['depth'][1,1]))
        label(im,(left,551),f'Absolute error   {err:.6f} mm' if tag!='sensor' else
                   f'Front precision   {doc["tolerance"]:.6f} mm',20,TEXT)
    draw.line((38,610,1570,610),fill=(59,74,79),width=2)
    label(im,(38,639),'Where triangle 30042 is visible along row 280',27,TEXT,'bold')
    label(im,(38,686),'The bars span its two boundaries. Zero is the centre of column 132. Tick spacing is one thousandth of a pixel.',20,DIM)
    x0=801
    scale=105000
    for i in range(-4,6):
        x=x0+i*scale/1000
        draw.line((x,738,x,945),fill=(141,155,164) if not i else (51,64,70),width=2 if not i else 1)
        label(im,(x,968),f'{i:+d}' if i else '0',18,DIM,'mono','mm')
    for j,(tag,name,col) in enumerate(keys):
        lo,hi=doc['cases'][tag]['limitsPx'][0]
        left=x0+scale*lo
        right=x0+scale*hi
        y=780+j*62
        label(im,(39,y),name,19,col,'bold','lm')
        draw.line((left,y,right,y),fill=col,width=6)
        for x in (left,right):
            draw.ellipse((x-7,y-7,x+7,y+7),fill=col)
        label(im,(1564,y),f'{1000*lo:+.3f} to {1000*hi:+.3f}',20,col,'mono','rm')
    label(im,(39,1021),'The whole-pixel trial misses the thin triangle. The corrected export covers the centre and recovers the first hit.',21,TEXT)
    export(im,CONTROL/'scan-witness.jpg')


if __name__=='__main__':
    plate(case())
