"""One scale and eye-height target. Only the primary angle changes between renders."""
import argparse
import json
from pathlib import Path
import numpy as np
from matplotlib.figure import Figure
from PIL import Image
from reference import setup,raw,sha,roster,HERE
from clay.project import Camera
from turnaround.rig import VIEWS


def bounds(image,cam,target):
    # The original fit cameras use quarter-resolution pixel centres. Express
    # only their isotropic scale and translation in target-centred model mm.
    # No rotation, reflection, facial warp or selective crop is fitted here.
    x,y=4*(cam.project(target)[:2]+.5)
    scale=4*cam.scale
    w,h=image.size
    return -x/scale,(w-x)/scale,(y-h)/scale,y/scale


def compare(name):
    source=HERE.parent/'68-ten-view/flat'/name
    out,stamp,parts,target,span=setup(name)
    clay=HERE.parent/'70-clay'/name
    fit=json.loads((clay/'report.json').read_text())
    audit=json.loads((clay/'audit.json').read_text())
    cameras={**fit['evidence'],**audit['heldEvidence']}
    result=json.loads((out/'flat.json').read_text())
    review=json.loads((source/'review.json').read_text())
    sheet=next(f for f in (source/'sheet.jpg',source/'sheet.png') if f.exists())
    if not sha(sheet)==result['sheet']==review['sha256']==fit['inputs']['sheet']:
        raise ValueError('Different source data')
    if not audit['latest']==fit['sha256']==stamp['sha']:
        raise ValueError('Registration does not correspond to this clay build')
    dark='#101c28'
    white='#f0f5f8'
    mint='#88e3d2'
    muted='#adbfcc'
    amber='#ffd085'
    fig=Figure(figsize=(12.8,15.4),dpi=135,facecolor=dark)
    def label(x,y,text,size,color=white,weight='normal',align='left'):
        fig.text(x/1280,1-y/1540,text,fontsize=size,color=color,weight=weight,
                 ha=align,va='center',family='DejaVu Sans')
    def panel(x,y,im,extent,background='white'):
        # Display every panel through the same window around the ear pivot.
        a=fig.add_axes([x/1280,1-(y+300)/1540,322/1280,300/1540])
        a.set_facecolor(background)
        a.imshow(im,extent=extent,interpolation='lanczos')
        a.set_xlim(-span*322/300,span*322/300)
        a.set_ylim(-span,span)
        a.set_xticks([])
        a.set_yticks([])
        for spine in a.spines.values():
            spine.set_visible(False)
    label(38,46,f'{name.capitalize()}    /    Camera angles',22,weight='bold')
    label(1242,46,'ONE CLAY HEAD      /      FIXED SCALE AND PIVOT',11,mint,'bold','right')
    columns=[242,582,922]
    for x,title,color in zip(columns,['Saved image','Estimated pose','Requested pose'],[white,amber,mint]):
        label(x+161,110,title,15,color,'bold','center')
    panels=(2,8,9,10)
    with Image.open(sheet) as im:
        for i,k in enumerate(panels):
            view=VIEWS[k-1]
            row=result['cells'][k-1]
            if row['name']!=view.name or row['index']!=k:
                raise ValueError('Camera order differs')
            axis=int(i>=2)
            degrees=row['templateRelativeDeg'][axis]
            goal=(row['targetDeg'][axis]+180)%360-180
            y=143+i*335
            label(38,y+80,f'CAMERA  {k:02}',11,mint,'bold')
            label(38,y+119,['Nose left','Nose right','From above','From below'][i],17,white,'bold')
            label(38,y+159,'Elevation' if axis else 'Azimuth',13,muted)
            label(38,y+199,f'{degrees:+.0f}°',17,amber,'bold')
            label(122,y+199,'→',16,muted,'normal','center')
            label(143,y+199,f'{goal:+d}°',17,mint,'bold')
            cam=Camera(*cameras[view.name]['camera'])
            crop=im.crop(review['cells'][k-1]['crop'])
            panel(columns[0],y,crop,bounds(crop,cam,target))
            for x,angle in zip(columns[1:],(degrees,goal)):
                az,el=(0,angle) if axis else (angle,0)
                render=raw(parts,az,el,640,span,center=target)
                panel(x,y,render,(-span,span,-span,span),'#283236')
    label(38,1490,'The middle column uses a landmark estimate. The right column uses the requested rotation.',13,white)
    label(38,1517,'Both clay renders use the same head, lighting and framing. Only the stated axis changes.  −45° equals 315°.',12,muted)
    fig.savefig(out/'comparison.jpg',pil_kwargs={'quality':95})


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('name')
    compare(roster([args.parse_args().name])[0])
