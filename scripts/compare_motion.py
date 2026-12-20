"""Record and join matched motion from an earlier cast and a validated rebuild.

Supply the same public control track to both viewer versions. The hidden
correctives, deformation, materials and hair remain those of each build.
The source clips are disposable. The schedule, manifests, mesh digests and
the side by side movie are the durable evidence.

"smile" and "speech" supply identical public controls at the clip rate.
"playback" additionally includes the change to the viewer's Smile action.
It sends exactly the same clip time and amount to both viewer versions.
"""
import argparse
import base64
import json
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from playwright.sync_api import sync_playwright

from plate import ROOT
from served_mesh import observe
sys.path.insert(0,str(ROOT/'pipeline'))
from beard_motion import schedule_id,viewer_sequence
from capture_set import digest,roster
from workflow import write


def schedule(mode,active):
    if mode=='playback':
        frames=len(viewer_sequence('smile',active))
        return [dict(action='Smile',at=i/(frames-1),amount=1.) for i in range(frames)]
    # Pose resolution belongs to the viewer being tested. Do not copy
    # internal weights made by one solver into another.
    return [dict(controls={k:v for k,v in row['controls'].items() if not k.startswith('__')},
                 motion=row['motion']) for row in viewer_sequence(mode,active)]


def rate(mode):
    # Smile is recorded at native clip timing. The 120 transition intervals
    # of the independent mixed turn take five seconds in this review.
    return 30 if mode in ('smile','speech','playback') else 24


@contextmanager
def encode(path,fps,shape=None):
    if shape:
        w,h=shape
        fmt=['-f','rawvideo','-s',f'{w}x{h}','-pix_fmt','bgr24']
    else:fmt=['-f','image2pipe','-c:v','mjpeg']
    cmd=['ffmpeg','-hide_banner','-loglevel','error','-y',*fmt,'-framerate',str(fps),
         '-i','-','-an','-vcodec','libx264','-threads','3','-pix_fmt','yuv420p',
         '-crf','15','-preset','fast','-movflags','+faststart',str(path)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as process:
        try:yield process.stdin
        finally:
            process.stdin.close()
            if process.wait():raise RuntimeError('Film encoding failed')


PREPARE="""async ({screen,wind,hz})=>{
    const a=studio.active
    await a.appearance('combined',true)
    if(!a.hair)throw Error('Missing moving groom')
    studio.light(screen.lighting,0)
    studio.debug('Beauty')
    const mm=a.info.ipd/a.info.pupilSpanMm
    const target=screen.targetMm||[0,-12,0]
    studio.skinView({angle:screen.yaw,offset:target.map(v=>v*mm),height:screen.heightMm*mm})
    const src=studio.canvas, canvas=document.createElement('canvas')
    if(src.width!==screen.width||src.height!==screen.height)throw Error('Canvas resolution changed')
    const w=canvas.width=src.width,h=canvas.height=src.height
    const ctx=canvas.getContext('2d',{alpha:false})
    const bg=ctx.createRadialGradient(w*.52,h*.47,0,w*.5,h*.46,h*.76)
    bg.addColorStop(0,'#4a565b')
    bg.addColorStop(1,'#0c1114')
    window.renderFrame=({controls,motion,action,at,amount})=>{
        const used=action?studio.drive(action,at,1,1,amount):studio.apply(controls,motion,1,1)
        a.hair.update(1/hz,wind,1,true)
        studio.render()
        ctx.fillStyle=bg
        ctx.fillRect(0,0,w,h)
        ctx.drawImage(src,0,0)
        return [canvas.toDataURL('image/jpeg',.98).split(',')[1],
                Object.fromEntries(Object.entries(used).filter(([k])=>!k.startsWith('__')))]
    }
    const camera=studio.saveCamera()
    const vec=v=>v.toArray().map(x=>+(x/mm).toFixed(5))
    return {subject:a.id,expressive:a.expressive,target:vec(camera.target),offset:vec(camera.offset),
            field:+studio.camera.fov.toFixed(7),activeHair:a.hair.profile?.heads?.[0]}
}"""


def publication(root,name,head,manifest):
    """Keep an unpublished first build distinguishable on every frame."""
    proof=root/'exports'/name/'published.json'
    if not proof.exists():return None
    data=json.loads(proof.read_text())
    if (data['subject']!=name or data['models']['lod0.glb']!=head or
            data['hair']!=json.loads(manifest.read_text())):
        raise ValueError('Publication does not match local evidence for '+name)
    return digest(proof)


def record(o,browser,name):
    base=o.viewer_root/'web/public/characters'/name
    path=o.out/name
    path.mkdir(parents=True,exist_ok=True)
    file=path/(o.mode+'.mp4')
    model=base/'lod0.glb'
    manifest=base/'hair/manifest.json'
    head=digest(model)
    if head!=json.loads(manifest.read_text())['heads'][0]:raise ValueError('Mismatched local hair')
    proof=publication(o.viewer_root,name,head,manifest)
    groom=digest(manifest)
    web=o.viewer_root/'web'
    def scripts():
        return {k:digest(web/k) for k in ('studio.js','performance.js','poses.js','beard.js','hair.js','oral.js')}
    code=scripts()
    screen=dict(width=o.width,height=o.height,heightMm=o.span,lighting=o.light,yaw=o.yaw)
    if o.target is not None:
        if not np.isfinite(o.target).all():raise ValueError('Nonfinite pupil-frame camera target')
        screen['targetMm']=o.target
    hz=rate(o.mode)
    page=browser.new_page(viewport=dict(width=o.width,height=o.height),device_scale_factor=1)
    errors=[]
    page.route('**/@vite/client',lambda req:req.fulfill(status=200,content_type='application/javascript',body=''))
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.on('console',lambda message:errors.append(message.text[:500]) if message.type=='error' else None)
    loaded=observe(page,name,0)
    try:
        page.goto(o.url.rstrip('/')+'/?test=1&c='+name+'&hair=1&lens=110&level=0')
        page.wait_for_function('window.ready===true',timeout=90000)
        pose=page.evaluate(PREPARE,dict(screen=screen,wind=o.wind,hz=hz))
        if pose['subject']!=name or loaded()!=head or pose['activeHair']!=head:raise ValueError('Different viewer rig')
        seq=schedule(o.mode,pose['expressive'])
        if o.limit:seq=seq[:o.limit]
        received=[]
        with encode(file,hz) as output:
            for i,frame in enumerate(seq):
                data,used=page.evaluate('q=>renderFrame(q)',frame)
                received.append(used)
                output.write(base64.b64decode(data))
                if i%hz==0:print(name,o.mode,i,len(seq),flush=True)
        if errors:raise RuntimeError(errors)
        if (digest(model)!=head or digest(manifest)!=groom or scripts()!=code
                or publication(o.viewer_root,name,head,manifest)!=proof):
            raise RuntimeError('Changed during motion capture')
        write(path/(o.mode+'.json'),dict(subject=name,mesh=head,hair=groom,scripts=code,publication=proof,
              screen=screen,camera=pose,wind=o.wind,mode=o.mode,frames=len(seq),fps=hz,inputs=schedule_id(seq),
              applied=schedule_id(received),video=digest(file),partial=bool(o.limit)))
        write(path/(o.mode+'-controls.json'),seq)
        if o.mode=='playback':write(path/'playback-applied.json',received)
    finally:page.close()


def comparable(a,b):
    if a.get('partial') or b.get('partial'):raise ValueError('Incomplete preview')
    if not b.get('publication'):raise ValueError('Unpublished rebuild')
    for key in ('subject','screen','wind','mode','frames','fps','inputs'):
        if a[key]!=b[key]:raise ValueError('Changed motion comparison '+key)
    if a['mode']!='playback' and a['applied']!=b['applied']:
        raise ValueError('Changed motion comparison applied')
    for key in ('target','offset','field'):
        if not np.allclose(a['camera'][key],b['camera'][key],atol=1.e-4,rtol=0.):
            raise ValueError('Changed camera '+key)


def title(name,mode,w,published):
    def font(n):
        try:return ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc',n)
        except OSError:return ImageFont.load_default(size=n)
    header=Image.new('RGB',(2*w,64),'#151c1f')
    draw=ImageDraw.Draw(header)
    desc={'turn':'Turning and speaking','mix':'Expression transitions','smile':'Matched smile','speech':'Speech',
          'playback':'Smile in the viewer'}[mode]
    for j,key in enumerate(('Before' if published else 'First trial','Rebuild')):
        draw.text((w*j+24,30),name.title()+'   /   '+desc,font=font(19),anchor='lm',fill='#f2efeb')
        draw.text((w*j+w-22,31),key.upper(),font=font(15),anchor='rm',fill='#b5dbd1' if j else '#bbc5c8')
    return np.asarray(header)[:,:,::-1]


def source(folder,name,mode):
    file=folder/name/(mode+'.mp4')
    report=json.loads(file.with_suffix('.json').read_text())
    if report['subject']!=name or report['mode']!=mode or digest(file)!=report['video']:
        raise ValueError('Mismatched input '+str(file))
    inputs=json.loads(file.with_name(mode+'-controls.json').read_text())
    if (len(inputs)!=report['frames'] or schedule_id(inputs)!=report['inputs'] or
            report['camera']['subject']!=name or report['camera']['activeHair']!=report['mesh']):
        raise ValueError('Changed control schedule or viewer asset '+name)
    if mode=='playback':
        expected=schedule('playback',report['camera']['expressive'])
        applied=json.loads(file.with_name('playback-applied.json').read_text())
        if (inputs!=expected or len(applied)!=len(inputs) or schedule_id(applied)!=report['applied']):
            raise ValueError('Changed viewer action '+name)
    return file,report


def join(o):
    clips=[]
    for name in roster(o.names):
        left,a=source(o.before,name,o.mode)
        right,b=source(o.after,name,o.mode)
        comparable(a,b)
        clips.append((left,right,a,b))
    screen=clips[0][2]['screen']
    w,h=screen['width'],screen['height']
    hz=rate(o.mode)
    path=o.out
    path.parent.mkdir(parents=True,exist_ok=True)
    timeline=[]
    count=0
    with encode(path,hz,(w*2,h+64)) as encoder:
        for left,right,a,b in clips:
            if a['screen']!=screen or a['fps']!=hz:raise ValueError('Mixed movie dimensions or rates')
            pair=[cv2.VideoCapture(str(p)) for p in (left,right)]
            name=a['subject']
            label=title(name,o.mode,w,bool(a.get('publication')))
            timeline.append(dict(start=count/hz,before=a,after=b))
            try:
                for i in range(a['frames']):
                    panels=[cap.read()[1] for cap in pair]
                    if any(f is None or f.shape!=(h,w,3) for f in panels):raise ValueError('Incomplete sequence')
                    frame=np.vstack([label,np.hstack(panels)])
                    if i==round(.43*a['frames']):cv2.imwrite(str(path.with_name(path.stem+'-'+name+'.jpg')),frame)
                    encoder.write(frame.tobytes())
                    count+=1
                if any(cap.read()[0] for cap in pair):raise ValueError('Extra frames')
            finally:
                for cap in pair:cap.release()
    write(path.with_suffix('.json'),dict(video=digest(path),fps=hz,frames=count,timeline=timeline))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode',choices=('turn','smile','speech','mix','playback'),default='turn')
    ap.add_argument('--names',nargs='+',required=True)
    ap.add_argument('--out',type=Path,required=True)
    cmd=ap.add_subparsers(dest='operation',required=True)
    cap=cmd.add_parser('record')
    cap.add_argument('--url',default='http://127.0.0.1:5189/')
    cap.add_argument('--viewer-root',type=Path,default=ROOT)
    cap.add_argument('--width',type=int,default=640)
    cap.add_argument('--height',type=int,default=720)
    cap.add_argument('--span',type=float,default=296.)
    cap.add_argument('--light',default='Capture')
    cap.add_argument('--wind',type=float,default=.42)
    cap.add_argument('--yaw',type=float,default=0.,help='Viewer camera angle in degrees around the target')
    cap.add_argument('--target',type=float,nargs=3,metavar=('X','Y','Z'),
                     help='Target from the midpoint of the pupils in model mm. Defaults to 0 -12 0.')
    cap.add_argument('--limit',type=int,default=0)
    combine=cmd.add_parser('join')
    combine.add_argument('--before',type=Path,required=True)
    combine.add_argument('--after',type=Path,required=True)
    opt=ap.parse_args()
    if opt.operation=='join':join(opt)
    else:
        with sync_playwright() as pw:
            app=pw.chromium.launch(channel='chrome',headless=True,args=['--enable-webgl','--ignore-gpu-blocklist','--enable-unsafe-swiftshader'])
            for subject in roster(opt.names):record(opt,app,subject)
            app.close()
