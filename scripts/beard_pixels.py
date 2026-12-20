"""Evaluate strand shimmer in a fixed pose or across a moving attachment.

Render the same fitted head with and without its strand layer at every
sample. A second temporal difference of that paired signal measures jumps
during constant-speed translation or rotation. A turning face also changes
its shading and reveals new features. Compare its paired signal only on
identical movements. With --peak-step, keep the camera fixed and interpolate
public inputs through the largest shaft turn in a verified runtime report.
Values are in 8-bit display levels.
"""
import argparse,base64,json
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
from playwright.sync_api import sync_playwright
from matched import subject,weights_for,ROOT
from served_mesh import observe
from capture_set import digest
from workflow import write


def transition(frames,index,steps):
    """Interpolate public weights. Resolve private correctives anew per sample."""
    if type(index) is not int or not 0<=index<len(frames)-1 or steps<3:
        raise ValueError('Invalid shaft interval')
    a,b=(f['controls'] for f in frames[index:index+2])
    keys=[key for key in sorted(a.keys()|b.keys()) if not key.startswith('__')]
    return [{k:(1-t)*a.get(k,0.)+t*b.get(k,0.) for k in keys}
            for t in np.linspace(0.,1.,steps)]


def peak(path,info,steps):
    from beard_motion import viewer_sequence,verified_runtime,schedule_id
    report=json.loads(path.read_text())
    mode=report['mode']
    if mode not in ('mix','smile','speech','turn'):raise ValueError('Unknown motion')
    verified_runtime(report,info,mode)
    frames=viewer_sequence(mode,info['subject'].get('performance')!='quiet')
    i=report['peakStep']
    controls=transition(frames,i,steps)
    return controls,dict(report=digest(path),mode=mode,first=i,last=i+1,
                         samples=schedule_id(controls),degrees=report['maxStepDegrees'])


def jumps(sequence):
    if len(sequence)<3:raise ValueError('Need a moving camera')
    change=np.diff(np.asarray(sequence,dtype='f'),n=2,axis=0)
    return dict(rms=round(float(np.sqrt(np.mean(change*change))),5),
                p99=round(float(np.percentile(abs(change),99)),5),
                p999=round(float(np.percentile(abs(change),99.9)),5),
                peak=round(float(np.max(abs(change))),5))


def capture(browser,o):
    name=o.subject
    home=o.assets/name
    o.out.mkdir(exist_ok=True,parents=True)
    orbit=getattr(o,'orbit',0.)
    background=getattr(o,'background','#192125')
    info=json.loads((home/'asset.json').read_text())
    stream=digest(home/'beard.bin')
    if stream!=info['beard']['sha256']:raise ValueError('Mismatched strand buffer')
    study=getattr(o,'peak_step',None)
    if study:
        if orbit or o.pose!='neutral':
            raise ValueError('The moving attachment study uses a fixed camera and its own poses')
        controls,interval=peak(study,info,o.steps)
    page=browser.new_page(viewport=dict(width=o.width,height=o.height))
    errors=[]
    page.route('**/@vite/client',lambda req:req.fulfill(status=200,content_type='application/javascript',body=''))
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.on('console',lambda e:errors.append(e.text[:600]) if e.type=='error' else None)
    loaded=observe(page,name,0)
    opts=SimpleNamespace(**vars(o),views=[],poses=[o.pose],mode=['Beauty'])
    subject(page,name,opts)
    mesh=loaded()
    if mesh!=digest(home/'lod0.glb') or mesh!=info['beard']['mesh']:
        raise ValueError('Mismatched geometry')
    if page.evaluate('studio.active.info.beard.sha256')!=stream:
        raise ValueError('Mismatched viewer hair')
    if not study:
        controls=[weights_for([o.pose],opts.mode)[o.pose]['Beauty']]*o.steps
    span=info['pupilSpanMm']
    center=np.asarray(info['framing']['mouth'])*span/info['ipd']+[0.,-13.,-11.]
    def shot(mode,yaw,enabled,j=0):
        # Move the camera tangent to the view plane. Orthographic projection
        # keeps every depth at the same image velocity.
        step=0. if study else j/(o.steps-1)
        r=np.radians(yaw+orbit*step)
        amount=0. if orbit else o.span/o.width*step
        offset=amount*np.array([np.cos(r),0.,-np.sin(r)])
        args=[controls[j],(center+offset).tolist(),span,o.span*o.height/o.width,mode,
              o.lighting,0.,1.,r,background,True]
        encoded=page.evaluate("""([q,groom])=>{
            studio.active.beard.combined=groom
            return calibrationShot(q)
        }""",[args,enabled])
        return base64.b64decode(encoded)
    stats=[]
    for angle in o.angles:
        change=[]
        skin=[]
        combined=[]
        for j in range(o.steps):
            pair=[]
            for strands in [False,True]:
                raw=shot('Beauty',angle,strands,j)
                if not j or getattr(o,'frames',False):
                    tile=f'-{j:03}' if j else ''
                    file=f'{angle}-'+('combined' if strands else 'skin')+tile+'.png'
                    (o.out/file).write_bytes(raw)
                pair.append(cv2.imdecode(np.frombuffer(raw,'B'),cv2.IMREAD_GRAYSCALE).astype('f'))
            skin.append(pair[0])
            combined.append(pair[1])
            change.append(pair[1]-pair[0])
        if o.components:
            for mode,strands,tag in [('Matte',False,'skin-matte'),('Matte',True,'matte'),('Albedo',False,'albedo')]:
                (o.out/f'{angle}-{tag}.png').write_bytes(shot(mode,angle,strands))
        stats.append(dict(angle=angle,total=jumps(combined),base=jumps(skin),
                          strands=jumps(change),meanEffect=float(np.mean(abs(np.array(change))))))
    if errors:raise RuntimeError(errors)
    if mesh!=digest(home/'lod0.glb') or stream!=digest(home/'beard.bin'):
        raise ValueError('Replaced during review')
    page.close()
    return dict(subject=name,mesh=mesh,beard=stream,pose=interval if study else o.pose,
                width=o.width,height=o.height,spanMm=o.span,centerMm=center.tolist(),
                lighting=o.lighting,background=background,samples=o.steps,
                travelPixels=0. if orbit or study else 1.,orbitDegrees=orbit,measurements=stats)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('subject')
    a.add_argument('--url',default='http://127.0.0.1:5189/')
    a.add_argument('--assets',type=Path,default=ROOT/'web/public/characters')
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--pose',default='neutral')
    a.add_argument('--lighting',default='Capture')
    a.add_argument('--span',type=float,default=155.)
    a.add_argument('--width',type=int,default=800)
    a.add_argument('--height',type=int,default=510)
    a.add_argument('--angles',nargs='+',type=float,default=[0.,47.])
    a.add_argument('--steps',type=int,default=9)
    a.add_argument('--orbit',type=float,default=0.,help='Turn this many degrees from each start angle in place of the slide.')
    a.add_argument('--peak-step',type=Path,help='Recheck the fastest shaft turn from a check_beard_runtime.py JSON.')
    a.add_argument('--background',default='#192125')
    a.add_argument('--frames',action='store_true',help='Save every frame of each paired sequence.')
    a.add_argument('--components',action='store_true')
    opt=a.parse_args()
    if opt.steps<3:a.error('The sweep needs at least three samples.')
    if not np.isfinite(opt.orbit):a.error('Use a finite camera turn.')
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,args=['--enable-webgl','--ignore-gpu-blocklist','--enable-unsafe-swiftshader'])
        result=capture(browser,opt)
        browser.close()
    write(opt.out/'pixels.json',result)
    print(json.dumps(result['measurements']))
