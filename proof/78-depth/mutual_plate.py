"""Paired GLB projections for the final independent-camera search."""
from common import np,HERE,read,sha
from render import Source,Clay,page,label,frame,extract,export,ImageDraw,TEXT,DIM,MINT,GOLD
from compare import check_export
from profile_plate import reference_path
from trace import surface
from clay.verify import Rig
import reserve_fit,mutual_fit,sys


def plate(n,kind):
    s=Source(n,kind)
    prior='ten-checked' if kind=='saved' else 'direct-checked'
    off='legacy' if kind=='saved' else 'directOff-checked'
    files={off:check_export(n,off),prior:check_export(n,prior),
          'reserve':reserve_fit.path(n,kind),'mutual':mutual_fit.path(n,kind)}
    folder=HERE/n/'mutual'
    observations=read(HERE/n/(kind+'-outlines.json'))
    rows=observations['methods']
    for k in ('reserve','mutual'):
        obj=read(HERE/n/k/(kind+'-outlines.json'))
        assert all(obj[z]==observations[z] for z in ('calibration','cameras','evidence'))
        rows.update(obj['methods'])
    assert all(sha(file)==rows[k]['glb'] for k,file in files.items())
    photo=kind=='saved'
    labels=['Reference','Study 75' if photo else 'Depth disabled','Ten views','Coverage correction','Joint descent']
    w=348
    W=72+5*w+4*12
    specs=[('front',358,193.),('front',241,0.),('left',316,117.),('right',316,117.),('right',321,191.)]
    H=218+sum(h+60 for k,h,_ in specs)+52
    title='A frontal section and the two profile tests'
    title2='The first two rows show the same front camera. The profiles share the reference outline in teal. The gold tick marks the row 19 mm below the pupil line.'
    group='Saved inputs' if kind=='saved' else 'One portrait'
    page1=page(W,H,n+'    /    '+group,title,title2)
    for i,tag in enumerate(labels):
        label(page1,(36+(w+12)*i+w/2,161),tag,22,GOLD if i==4 else MINT,'bold','ma')
    models={k:Clay(s.fixture.geometry(file)[0]) for k,file in files.items()}
    y=205
    for j,(key,h,mm) in enumerate(specs):
        size=w,h
        cam=s.camera(key)
        if j==0:
            box=frame(cam.project(np.array([0.,-13.,0.]))[:2],mm*cam.scale,size)
        elif j==1:
            box=s.closeup(key,size,['bridge','tip','wings','nostrils'],1.32)
        elif j<4:
            box=frame(cam.project(np.array([0.,-28.,0.]))[:2],mm*cam.scale,size)
        else:
            box=frame(cam.project(np.array([0.,-6.,-68.]))[:2],mm*cam.scale,size)
        page1.paste(extract(s.source(key),box,size),(36,y))
        caption='Reference depth' if s.range_only(key) else 'Reference'
        left=[caption+' · Front','Width at 19 mm','Left offset','Right offset',
              'Reference depth' if s.range_only(key) else 'Right view'][j]
        label(page1,(36+w/2,y+h+9),left,19,DIM,'bold','ma')
        for i,k in enumerate(files,1):
            x=36+(w+12)*i
            tile=models[k].draw(cam,box,size,aa=3)
            if j in (2,3):
                rec=rows[k]['views'][key]['profile']
                path=reference_path(rec,s.shape(key)[0],box,size)
                d=ImageDraw.Draw(tile)
                d.line(path,fill=MINT,width=2)
                mark=rec['line19']
                cx,cy=min(path,key=lambda p:abs(p[1]-(mark['row']+.5-box[1])*h/box[3]))
                d.line((cx-14,cy,cx+14,cy),fill=GOLD,width=3)
                text=f"{mark['forwardMm']:+.2f} mm"
            elif j==1:
                measure=surface(*Rig(files[k]).parts['Skin'])
                width=next(r['width'] for r in measure if r['below']==19)
                text=f"{width:.1f} mm"
            else:
                r=s.report(k,key) if k in (off,prior) else read(HERE/n/k/(kind+'-scores.json'))['views'][key]
                text=f"Within depth limit   {r['depth']['within']*100:.2f}%"
            page1.paste(tile,(x,y))
            label(page1,(x+w/2,y+h+9),text,19,GOLD if i==4 else TEXT,'normal','ma')
        y+=h+60
    note='The original Arun sheet failed colour review. Every reference from that sheet is shown as depth.' if s.old else 'The widths are half-height sections at model scale. Positive profile offsets extend forward past the measured outline.'
    label(page1,(36,H-53),note,20,DIM)
    export(page1,folder/(kind+'-plate.jpg'))


if __name__=='__main__':
    for job in sys.argv[1:]:
        plate(*job.split('/'))
