"""Paired profile images and measured outlines. Geometry and evidence remain fixed."""
import sys
from render import (HERE,CACHE,BG,DIM,TEXT,MINT,GOLD,ImageDraw,Clay,
                    label,export,page,Source,frame,extract,read,np,check_export,sha)


def reference_path(record,width,box,size):
    x,y,w,h = box
    path = []
    for i,c in enumerate(record['referenceColumns']):
        if c is None:
            continue
        u = width-1-c if record['mirrored'] else c
        path.append(((u+.5-x)*size[0]/w,(i+record['originRow']+.5-y)*size[1]/h))
    return path


def draw(name,kind,pilot=False,*,opposed=False):
    s = Source(name,kind)
    path = HERE/name
    source = read(path/(kind+'-outlines.json'))
    rows = source['methods']
    close = kind=='saved'
    method = 'ten' if close else 'direct'
    labels = ['legacy' if close else 'directOff-checked','four-checked' if close else 'directFour-checked',
              method+'-checked','balanced']
    base = CACHE/name/'balanced' if pilot else path/'balanced'
    extra = read(base/(kind+'-outlines.json'))
    for k in ('cameras','evidence','calibration'):
        assert source[k]==extra[k]
    rows.update(extra['methods'])
    if opposed:
        labels = [method+'-checked','balanced','reserve','hull']
        for variant in ('reserve','hull'):
            alternative = read(path/variant/(kind+'-outlines.json'))
            for k in ('cameras','evidence','calibration'):
                assert source[k]==alternative[k]
            rows.update(alternative['methods'])
    mesh = []
    for m in labels:
        file = CACHE/name/m/method/'clay.glb' if m in ('balanced','reserve','hull') else check_export(name,m)
        assert sha(file)==rows[m]['glb']
        mesh.append(Clay(s.fixture.geometry(file)[0]))
    w,h = 372,492
    im = page(5*(w+12)+60,2*h+352,name+'     /     '+('Saved observations' if close else 'Replacement sheet'),
              'Constraining the two profiles together' if opposed else 'How far the profile projects',
              'Teal follows the measured outline. The gold tick marks the row 19 mm below the camera origin. Positive values extend forward past the reference.')
    captions = [('Measured depth' if s.range_only('left') else 'Reference'),
                'Study 75' if close else 'Depth off','Four views','Ten views','Coupled fit']
    if opposed:
        captions[1:] = ['Ten views','Coupled fit','Coverage correction','Opposing outlines']
    for i,c in enumerate(captions):
        label(im,(36+(w+12)*i+w/2,160),c,22,MINT,'bold','ma')
    for j,key in enumerate(('left','right')):
        y = 198+(h+56)*j
        cam = s.camera(key)
        size = (w,h)
        center = cam.project(np.array([0.,-38.,-7.]))[:2]
        box = frame(center,104*cam.scale,size)
        im.paste(extract(s.source(key),box,size),(36,y))
        label(im,(36+w/2,y+h+9),key.title()+' profile',19,DIM,'bold','ma')
        data = rows[labels[0]]['views'][key]['profile']
        points = reference_path(data,s.shape(key)[0],box,size)
        for i,(tag,geometry) in enumerate(zip(labels,mesh,strict=True),1):
            x = 36+(w+12)*i
            rec = rows[tag]['views'][key]['profile']
            assert data['referenceColumns']==rec['referenceColumns']
            img = geometry.draw(cam,box,size)
            zone = ImageDraw.Draw(img)
            zone.line(points,fill=MINT,width=2)
            line = rec['line19']
            cx,cy = min(points,key=lambda q:abs(q[1]-(line['row']+.5-box[1])*h/box[3]))
            zone.line((cx-22,cy,cx+22,cy),fill=GOLD,width=3)
            im.paste(img,(x,y))
            excess = line['forwardMm']
            median = rec['sections']['tip']['covered']['signedMedian']
            label(im,(x+w/2,y+h+9),f"Row {excess:+.2f} mm    ·    Tip {median:+.2f} mm",18,TEXT,'bold','ma')
    label(im,(36,im.height-40),'Tip is the median signed offset across the fixed tip rows. All surfaces use the same camera and light. The transverse width is a separate measurement.',19,DIM)
    name = kind+('-opposed.jpg' if opposed else '-profiles.jpg')
    export(im,(base if pilot else path)/name)


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--opposed',action='store_true')
    parser.add_argument('tasks',nargs='+')
    args = parser.parse_args()
    for job in args.tasks:
        draw(*job.split('/'),opposed=args.opposed)
