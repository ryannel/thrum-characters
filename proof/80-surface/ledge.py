"""Reproject the saved input stamps in exactly the same profile camera."""
from scan import *
from publish_step import WEB
from raster import raster,interp
from render import label,BG,MINT,TEXT,DIM


def render_stamp(s,card,cam,w,h):
    rec=read(CACHE/card)
    from mesh_store import payload as read_payload
    payload=read_payload(WEB/(rec['key']+'.bin'))
    q=np.frombuffer(payload,'f',3*rec['count']).reshape(-1,3)
    t=np.frombuffer(payload,'uint32',3*rec['triangles'],offset=q.nbytes).reshape(-1,3)
    colors=np.frombuffer(payload,'uint8',offset=q.nbytes+t.nbytes).reshape(-1,3)
    view=s.camera('front')
    v=view.unproject(q)
    hit,bar,_=raster(cam.project(v),t,w,h)
    ok=hit>=0
    n=(interp(colors,t,hit[ok],bar[ok])/127.5-1)*[-1,1,1]
    n=n@view.R@cam.R.T
    rgb=np.zeros((h,w,3),np.uint8)
    rgb[:]=[35,49,56]
    strength=.68+.28*np.clip(n@[-.63,.65,.42],0,1)
    rgb[ok]=strength[:,None]*[226,210,190]
    return Image.fromarray(rgb),ok


def run(s):
    # Centre on the example pair from band.json, then lock the camera.
    pair=read(OUT/'band.json')['sample']
    p=pair[1]
    c=s.camera('left')
    x,y,_=c.project(s.camera('front').unproject([p['x'],p['y'],p['corrected']]))
    w,h=840,625
    cam=c.resample(1.25,origin=(x*1.25-310,y*1.25-310))
    page=Image.new('RGB',(2*w+72,h+140),BG)
    report={'camera':cam.record(),'width':w,'height':h}
    for i,(name,card) in enumerate([('Before','card.json'),('After','corrected-card.json')]):
        img,ok=render_stamp(s,card,cam,w,h)
        a=24+i*(w+24)
        label(page,(a,17),name,30,MINT,'bold')
        page.paste(img,(a,64))
        radius=round(5*cam.scale)
        rows=ok[310-radius:311+radius]
        assert rows.any(axis=1).all()
        delta=np.abs(np.diff(rows.argmax(1)))/cam.scale
        stats=dict(maxStepMm=delta.max(),p95StepMm=np.percentile(delta,95),mesh=read(CACHE/card)['key'])
        report[name]=stats
        print(name,stats)
        label(page,(a,h+80),f"Largest profile step across adjacent rows near the band   {delta.max():.2f} mm",21,TEXT)
    page.save(OUT/'profile.jpg',quality=98,subsampling=0)
    save(OUT/'ledge.json',report)


if __name__=='__main__':
    run(inputs(sys.argv[1]))

