"""Private, read-only snapshots, published atomically after completion."""
from scan import *
from PIL import ImageDraw
from datetime import datetime,timezone
from hashlib import sha256
WEB=CACHE/'live'
WEB.mkdir(exist_ok=True)
TITLES=['Portrait','Left ¾','Left','Left rear','Back','Right rear','Right','Right ¾','Crown','Under jaw']


def plates(s):
    views={}
    for title,key in zip(TITLES,('front',*s.ring[1:]),strict=True):
        cam=s.camera(key)
        color=s.source(key)
        w,h=color.size
        with np.load(s.native/(key+'.npz')) as file:
            normal=Image.fromarray(file['normal'])
            z,domain=file['z'],file['domain']
            lo,hi=np.percentile(z[domain],[.1,99.9])
            depth=Image.fromarray(np.uint8(np.where(domain,np.clip((z-lo)*218/(hi-lo)+24,24,242),14)))
        for k,img in [('photo',color),('normal',normal),('depth',depth)]:
            img.thumbnail((1800,1800),Image.Resampling.LANCZOS)
            img.save(WEB/(key+'-'+k+'.jpg'),quality=96,subsampling=0)
        edge=max(cv2.findContours(domain.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],key=cv2.contourArea)
        line=cv2.approxPolyDP(edge,.95,True).reshape(-1,2).tolist()
        views[key]=dict(title=title,w=w,h=h,**cam.record(),edge=line,depth=[lo,hi])
    save(WEB/'views.json',views)


def update(title,description,v=None,t=None,*,current,active=True):
    file=WEB/'steps.json'
    doc=read(file) if file.exists() else dict(steps=[])
    if v is not None:
        assert np.isfinite(v).all() and np.min(t)>=0 and np.max(t)<len(v)
        payload=np.float32(v).tobytes()+np.uint32(t).tobytes()
        key=sha256(payload).hexdigest()[:16]
        (WEB/(key+'.bin')).write_bytes(payload)
        item=dict(key=key,count=len(v),triangles=len(t),title=title,description=description)
        doc['steps']=[q for q in doc['steps'] if q['title']!=title]+[item]
    for rec in doc['steps']:
        rec['sky']=(WEB/(rec['key']+'.ao')).exists()
    doc.update(current=current,active=active,updated=datetime.now(timezone.utc).isoformat())
    save(WEB/'pending.json',doc)
    (WEB/'pending.json').replace(file)


if __name__=='__main__':
    s=inputs('orla')
    plates(s)
    p=load(s,'front')
    update('Front only','Built from the portrait depth and normals. Turn to either side to see where the scan ends.',
           *p.grid(),current='Checking projection against both profiles')
