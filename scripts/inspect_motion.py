"""Short matched movie of two private viewers on the same head and timeline.

Keep exploratory work distinct from compare_motion.py's publication proof.
Both instances evaluate their own viewer actions at exactly the same times.
"""
import argparse
import base64
import json
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from playwright.sync_api import sync_playwright
from compare_motion import PREPARE,encode,digest
from served_mesh import observe


def title(name,mode,w):
    try:
        font=ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc',18)
    except OSError:
        font=ImageFont.load_default(size=18)
    header=Image.new('RGB',(2*w,52),'#151c1f')
    draw=ImageDraw.Draw(header)
    for i,stage in enumerate(('Before','Working preview')):
        draw.text((w*i+18,26),name.title()+'   /   '+mode,font=font,anchor='lm',fill='#f2efeb')
        draw.text((w*(i+1)-18,26),stage,font=font,anchor='rm',fill='#b5dbd1' if i else '#bbc5c8')
    return np.asarray(header)[:,:,::-1]


def start(browser,url,name,errors,screen,fps,wind,flat):
    page=browser.new_page(viewport=dict(width=screen['width'],height=screen['height']))
    page.route('**/@vite/client',lambda req:req.fulfill(status=200,content_type='application/javascript',body=''))
    page.on('pageerror',lambda err:errors.append(str(err)))
    page.on('console',lambda msg:errors.append(msg.text[:600]) if msg.type=='error' else None)
    fetch=observe(page,name,0)
    page.goto(url.rstrip('/')+'/?test=1&hair=1&lens=110&lod=0&c='+name)
    page.wait_for_function('window.ready===true',timeout=65000)
    camera=page.evaluate(PREPARE,dict(screen=screen,wind=wind,hz=fps))
    head=fetch()
    if camera['activeHair']!=head or camera['subject']!=name:
        raise ValueError('Incompatible groom or camera')
    inputs=page.evaluate("""flat=>{
      const a=studio.active
      if(flat){
        studio.debug('Albedo')
        a.obj.getObjectByName('Hair').visible=false
      }
      window.sampleFrame=({yaw,key,action,at})=>{
        studio.orbitAt(yaw)
        studio.light('Capture',key)
        return window.renderFrame({action,at,amount:1})[0]
      }
      return {cards:a.hair.profile.resources['lod0.glb'],strands:a.hair.profile.strands?.sha256,
              skin:a.info.resources[a.info.surfaceStudy?'surfaces/study-colour.png':'surfaces/combined.jpg']}
    }""",flat)
    return page,camera,dict(head=head,**inputs)


def render(browser,writer,opts,case):
    name,mode=case.split('/')
    flat=mode=='Flat'
    action='Speech' if flat else mode
    seconds={'Speech':5.8,'Smile':4.2,'Soft':4.6}[action]
    n=round(seconds*opts.fps)
    w=opts.size
    header=title(name,mode,w)
    view=dict(width=w,height=w,lighting='Capture',yaw=0,
              targetMm=[0,-27,4] if flat else [0,-5,-26],heightMm=186 if flat else 285)
    errors=[]
    pair=[start(browser,url,name,errors,view,opts.fps,opts.wind,flat) for url in (opts.before,opts.after)]
    if pair[0][1]!=pair[1][1]:
        raise ValueError('Camera or head changed')
    record=dict(name=name,mode=mode,camera=pair[0][1],screen=view,before=pair[0][2],study=pair[1][2],samples=[])
    for i in range(n):
        t=i/(n-1)
        pose=dict(action=action,at=t,yaw=0. if flat else float(np.sin(2*np.pi*t)*(.95 if action=='Speech' else .48)),
                  key=float(57*np.cos(2*np.pi*t)))
        panels=[]
        for page,_,_ in pair:
            jpg=base64.b64decode(page.evaluate('q=>sampleFrame(q)',pose))
            panels.append(cv2.imdecode(np.frombuffer(jpg,dtype='uint8'),cv2.IMREAD_COLOR))
        if errors:raise ValueError(errors[0])
        writer.write(np.vstack([header,np.hstack(panels)]).tobytes())
        record['samples'].append(pose)
    for page,_,_ in pair:page.close()
    print(case,n,'frames',flush=True)
    return record


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cases',nargs='+',help='Subject/action such as ren/Flat or orla/Smile')
    p.add_argument('--before',required=True)
    p.add_argument('--after',required=True)
    p.add_argument('--fps',type=int,default=15)
    p.add_argument('--wind',type=float,default=.42)
    p.add_argument('--size',type=int,default=620)
    p.add_argument('--out',type=Path,required=True)
    opt=p.parse_args()
    if any(u.scheme not in ('http','https') or u.hostname not in ('127.0.0.1','localhost','::1')
           for u in map(urlparse,(opt.before,opt.after))):
        p.error('Use local viewers')
    if not 1<=opt.fps<=120 or opt.size<420 or opt.size%2 or not np.isfinite(opt.wind):
        p.error('Use 1-120 fps, an even panel width of at least 420 and a finite wind setting')
    if opt.out.suffix!='.mp4' or opt.out.exists() or opt.out.with_suffix('.json').exists():
        p.error('Use a fresh mp4 path')
    if not all(name.partition('/')[0].replace('-','').replace('_','').isalnum() and
               name.partition('/')[2] in ('Smile','Soft','Speech','Flat') for name in opt.cases):
        p.error('Expected an ID and a supported action')
    opt.out.parent.mkdir(parents=True,exist_ok=True)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,args=['--enable-webgl','--ignore-gpu-blocklist','--enable-unsafe-swiftshader'])
        with encode(opt.out,opt.fps,(2*opt.size,opt.size+52)) as writer:
            items=[render(browser,writer,opt,c) for c in opt.cases]
        browser.close()
    report=dict(review='Working preview',fps=opt.fps,wind=opt.wind,lens=110,sha256=digest(opt.out),clips=items)
    opt.out.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
