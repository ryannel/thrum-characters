"""One side-by-side render and matching crops, with automatic error localization.

All measurements address fixed native pixels. The labelled crops are for
review only and never supplied to a solver. The same test also runs on the
full image, including areas absent from a capture or missed by a candidate.
"""
import sys
from pathlib import Path
sys.path.insert(1,str(Path(__file__).resolve().parents[1]/'78-depth'))
from locked import (CACHE, OUT, inputs, Camera, unit, unpack, read, save, np,
                    raster, quantiles, Image, cv2)
from raster import interp
from depth.stereo import deviations

LOOK = {
    'high': (.30,.015,.51,.30),
    'side': (.555,.321,.29,.315),
    'low': (.218,.61,.535,.278),
    'face': (.115,.301,.42,.421),
}

CODES=np.float32([-127.5,127.5,127.5])


def paint(n,visible):
    out=np.zeros(n.shape,'uint8')
    out[visible]=np.rint((127.5+n[visible]*CODES).clip(0,255)).astype('uint8')
    return out


def render(cam,first,size,q,t,rgb,geom=False,*,exterior_only=False):
    from depth.section import raster_camera
    world=first.unproject(q)
    pos=q if cam is first else cam.project(world).astype('f')
    hit,b,d=raster_camera(cam,pos,t,*size,exterior_only=exterior_only)
    ok=hit>=0
    field=np.zeros((*ok.shape,3),'f')
    for start in range(0,len(d),128):
        r=slice(start,start+128)
        m=ok[r]
        if m.any():
            c=interp(rgb,t,hit[r][m],b[r][m])
            field[r][m]=((c-127.5)/CODES)@first.R@cam.R.T
    normal=None
    if geom:
        # Viewer uses area-weighted vertex normals on actual exported triangles.
        screen=pos
        pos=np.float32(world@cam.R.T)
        vertex=np.zeros_like(pos)
        for k in range(0,len(t),200000):
            tri=t[k:k+200000]
            a,b1,c=(pos[tri[:,j]] for j in range(3))
            val=np.cross(b1-a,c-a)
            for i in range(3):
                np.add.at(vertex,tri[:,i],val)
        vertex=unit(vertex)
        normal=np.zeros_like(field)
        for start in range(0,len(d),128):
            r=slice(start,start+128)
            m=ok[r]
            if m.any():
                n=unit(interp(vertex,t,hit[r][m],b[r][m]))
                tri=t[hit[r][m]]
                a,b1,c=(screen[tri[:,j],:2] for j in range(3))
                u,v=b1-a,c-a
                back=u[:,0]*v[:,1]>u[:,1]*v[:,0]
                normal[r][m]=np.where(back[:,None],-n,n)
    return hit,d,field,normal


def largest(mask):
    count,l,stats,_=cv2.connectedComponentsWithStats(mask.astype('uint8'),8)
    ranks=np.argsort(-stats[1:,4],kind='stable')[:6]+1
    return dict(pixels=int(mask.sum()),components=count-1,largest=stats[ranks].tolist())


def differences(pred,target,common,step=1):
    """Where do adjacent rendered directions differ more than measured?
    Use chord differences without discarding the length of normal codes.
    """
    jump=np.zeros(common.shape,'f')
    for axis in (0,1):
        a,b=((slice(None,-step),slice(None)),(slice(step,None),slice(None))) if not axis else (
             (slice(None),slice(None,-step)),(slice(None),slice(step,None)))
        both=common[a]&common[b]
        def norm(d):
            return np.sqrt(np.einsum('ijk,ijk->ij',d,d))
        err=norm(pred[b]-pred[a])-norm(target[b]-target[a])
        jump[a]=np.maximum(jump[a],np.where(both,err,0.))
    return jump


def review(s,cam,mesh,name,*,key='left45',directory=CACHE,details=True,geo=False,save_pixels=False,first=None,base_count=None):
    if first is None:first=s.camera('front')
    q,t,n=mesh
    w,h=s.shape(key)
    hit,d,pred,triangle=render(cam,first,(w,h),q,t,n,geom=geo)
    with np.load(s.native/(key+'.npz')) as ref:
        dom=ref['domain']
        valid_depth=ref['valid']
        valid=ref['normalValid']
        target=(ref['normal'].astype('f')-127.5)/CODES
    ok=hit>=0
    common=ok&valid&dom
    def angle(field):
        dot=np.einsum('ijk,ijk->ij',unit(field),unit(target))
        return np.float32(np.rad2deg(np.arccos(np.clip(dot,-1.,1.))))
    err=angle(pred)
    jump=differences(pred,target,common)
    delta=pred-target
    diff=np.sqrt(np.einsum('ijk,ijk->ij',delta,delta))
    def crop(box):
        x,y,a,b=box
        return np.s_[y:y+b,x:x+a]
    boxes=dict(full=[0,0,w,h])
    if key in ('left45','right45'):
        for label,(x,y,width,height) in LOOK.items():
            if key=='right45':
                x=1.-x-width
            boxes[label]=np.rint(np.array([x,y,width,height])*[w,h,w,h]).astype(int).tolist()
    from hashlib import sha256
    fingerprint=sha256()
    for values in (q,t,n):fingerprint.update(memoryview(np.ascontiguousarray(values)))
    result=dict(camera=cam.record(),portrait=first.record(),export=fingerprint.hexdigest()[:16],
                name=name,view=key,source=s.raw['views'][key]['pack'],
                areas={},deviations=deviations(err,dom,ok,valid))
    if details:
        result['abrupt']={}
        for stride in (1,4,16):
            val=jump if stride==1 else differences(pred,target,common,stride)
            result['abrupt'][str(stride)]={str(deg):largest(val>2*np.sin(np.deg2rad(.5*deg))) for deg in (5,10,20)}
    ref=paint(target,dom)
    rendered=paint(pred,ok)
    def write(label,im):
        if s.target=='single' and not save_pixels:return
        from PIL import ImageDraw, ImageFont
        trial=not name.startswith(('start-','stereo-'))
        tile=Image.fromarray(im).convert('RGB')
        panel=Image.new('RGB',(tile.width,tile.height+34),'#142024')
        panel.paste(tile,(0,34))
        draw=ImageDraw.Draw(panel)
        font=ImageFont.load_default(size=15)
        first_label='Mesh normals' if label=='surface' else 'Reference'
        mode='Clay' if label=='surface' else 'Sculpt'
        who='Offline trial '+name if trial else ('Earlier mesh' if name.startswith('start-') else 'Exported mesh')
        draw.text((10,7),first_label,fill='#d5e6e5',font=font)
        draw.text((tile.width//2+10,7),who+'   /   '+mode,fill=('#ffcc7b' if trial else '#89dfd2'),font=font)
        panel.save(directory/(name+'-'+label+'.jpg'),quality=98,subsampling=0)
    def small(im):
        return cv2.resize(im,(693,round(693*h/w)),interpolation=cv2.INTER_AREA)
    for label,box in boxes.items():
        r=crop(box)
        m=common[r]
        degrees=err[r][m]
        area=dict(box=box,samples=int(dom[r].sum()),available=int(m.sum()),
                  missed=int((dom[r]&~ok[r]).sum()),extra=int((~dom[r]&ok[r]).sum()),
                  angular=quantiles(degrees),vector=quantiles(diff[r][m]),
                  over45=int((degrees>45.).sum()),excessJump10=int((jump[r]>.17431).sum()))
        result['areas'][label]=area
        print(label,*[round(area['angular'][k],2) for k in ('median','p95')],area['over45'],
              area['excessJump10'],area['missed'],area['extra'])
        if label=='full':
            write(label,np.hstack([small(ref),small(rendered)]))
        elif details:
            write(label,np.hstack([ref[r],rendered[r]]))
    if geo:
        result['vertexDegrees']=quantiles(angle(triangle)[common])
        print('geometry',result['vertexDegrees'])
        def clay(n):
            keylight=np.maximum(0.,np.einsum('ijk,k->ij',unit(n),[.57,.74,.36]))
            fill=.18+.24*unit(n)[:,:,2]
            i=(keylight*.74+fill).clip(.01,1.)**.62
            return np.where(ok[:,:,None],i[:,:,None]*[226,206,173],19).astype('uint8')
        write('surface',np.hstack([small(paint(triangle,ok)),small(clay(triangle))]))
    if save_pixels:
        np.savez(directory/(name+'-pixels.npz'),hit=hit,d=d,pred=pred,target=target,err=err,
                 domain=dom,valid=valid,jump=jump)
    if key=='left45' or s.target=='single':
        from depth.inspection import pair, projected_spans
        with np.load(CACHE/s.name/(key+'-decoded.npz')) as decoded:
            if decoded['pack']!=s.raw['views'][key]['pack']:
                raise ValueError('Mismatched depth source')
            measured=decoded['raw']
        from depth.coverage import gaps
        pos = q if cam is first else np.float32(cam.project(first.unproject(q)))
        extent = projected_spans(pos, t, hit) if geo else None
        seams=gaps(pos,t,dom) if geo else None
        if base_count is None and (CACHE/'corrected-card.json').exists():
            base_count=read(CACHE/'corrected-card.json')['triangles']
        extension=hit>=base_count if key!='front' and base_count and base_count<len(t) else None
        footprint=None
        if details and geo and extension is not None:
            from depth.footprint import uncovered
            footprint=uncovered(pos,t,dom)
        fixed=pair(measured,d,target,pred,triangle,dom,ok,valid_depth,valid,cam.scale*s.fixture.span,
                   full=details,subpixels=seams,extension=extension,footprint=footprint,extent=extent)
        if seams is not None:
            print('interior subpixels missed',fixed['seams']['missed'],'of',fixed['seams']['samples'])
        result['rays']=fixed
        print('depth',fixed['depth'],'extra depth steps',fixed['steps']['1']['depthOver1mm']['pixels'])
        print('worst', {k:(rows[0]['x'],rows[0]['y']) for k,rows in fixed['focus'].items() if rows})
        # Identical conversion, white point and black point in both columns.
        lo,hi=np.percentile(measured[dom&valid_depth],[.1,99.9])
        fixed['displayRangeMm']=[lo,hi]
        def shade(z,m):
            return np.uint8(np.where(m,np.clip((z-lo)*218/(hi-lo)+24,24,242),14))
        zr,zp=shade(measured,dom&valid_depth),shade(d,ok)
        write('depth',np.hstack([small(zr),small(zp)]))
        if details:
            for field,rows in fixed['focus'].items():
                if not rows:continue
                region=crop(rows[0]['box'])
                left,right=ref,rendered
                if field in ('depth','rangeEdge'):
                    left,right=zr,zp
                if field in ('surface','surfaceEdge','creases'):
                    right=paint(triangle[region],ok[region])
                    left=ref[region]
                    region=np.s_[:,:]
                write('focus-'+field,np.hstack([left[region],right[region]]))
    save(directory/(name+'-report.json'),result)
    return result


if __name__=='__main__':
    s=inputs(sys.argv[1])
    doc=read(OUT/(sys.argv[2]+'.json'))
    key='front' if '--front' in sys.argv else 'left45'
    from depth.section import Portrait
    cam=s.camera(key) if key=='front' else (Portrait if 'center' in doc['camera'] else Camera)(**doc['camera'])
    first=s.camera('front')
    if 'portraitCamera' in doc:
        from depth.section import Portrait
        first=Portrait(**doc['portraitCamera'])
        if key=='front':cam=first
    review(s,cam,unpack(doc['merged']),sys.argv[2]+'-'+key,key=key,geo='--geo' in sys.argv,first=first,
           save_pixels='--pixels' in sys.argv,directory=OUT if '--proof' in sys.argv else CACHE)

