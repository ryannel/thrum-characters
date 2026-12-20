"""Compare all ten generated silhouettes with the actual clay image sent.

Use one scale and translation from panel 1, repeated at each grid centre.
No optimisation of other panels, rotation, mirroring or anisotropic resizing.
"""
import argparse
import json

import cv2
import numpy as np
from matplotlib.figure import Figure
from PIL import Image
from trial import HERE, VIEWS, roster, sha


def silhouette(rgb, clay):
    if clay:
        # Tolerate JPEG noise on the plain background.
        foreground=np.max(np.abs(rgb.astype(np.int16)-rgb[0,0]),axis=2)>30
    else:
        foreground=rgb.min(2)<215
    contours,_=cv2.findContours(foreground.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError('Missing silhouette')
    return cv2.drawContours(np.zeros_like(foreground,dtype='uint8'),
                            [max(contours,key=cv2.contourArea)],-1,1,cv2.FILLED)


def cell(sheet,i):
    r,c=divmod(i,5)
    w,h=sheet.width/5,sheet.height/2
    return np.asarray(sheet.crop((round(c*w),round(r*h),round((c+1)*w),round((r+1)*h))).convert('RGB'))


def registration(actual,reference):
    x,y,w,h=cv2.boundingRect(actual)
    a,b,u,v=cv2.boundingRect(reference)
    scale=v/h
    shift=np.array([a+u/2,b])-scale*np.array([x+w/2,y])
    return np.column_stack((np.eye(2)*scale,shift))


def measure(name,description=False,generic=False,swap=False,short_swap=False,portrait_swap=False):
    variant='swap-control' if swap else 'generic-control' if generic else ('description' if description else 'clay-camera')
    if short_swap:
        variant='short-swap'
    if portrait_swap:
        variant='portrait-swap'
    dest=HERE/variant/name
    target=HERE/('generic' if generic or swap or short_swap or portrait_swap else name)/'target.jpg'
    sheet=next(f for f in (dest/'sheet.jpg',dest/'sheet.png') if f.exists())
    receipt=json.loads((dest/'sheet.json').read_text())
    if receipt['inputs']['target.jpg']!=sha(target) or receipt['sha256']!=sha(sheet):
        raise ValueError('Unexpected input or output')
    if portrait_swap:
        if receipt['inputs']!={'front.png':sha(HERE.parents[1]/'sources'/name/'front.png'),'target.jpg':sha(target)}:
            raise ValueError('Expected the verified portrait and generic sheet')
    elif variant!='clay-camera' and set(receipt['inputs'])!={'target.jpg'}:
        raise ValueError('Expected the camera reference alone')
    report=dict(sheet=receipt['sha256'],target=receipt['inputs']['target.jpg'],cells=[])
    fig=Figure(figsize=(15,7.3),dpi=125,facecolor='#101d2a')
    title=name.capitalize()+{'generic-control':'   ·   Generic guide','description':'   ·   Written identity',
                             'swap-control':'   ·   Character swap','short-swap':'   ·   Short swap',
                             'portrait-swap':'   ·   Two-image swap'}.get(variant,'')
    fig.text(.025,.933,f'{title}    /    Clay outline against generated silhouette',color='white',weight='bold',size=18)
    fig.text(.025,.883,'Teal traces the input clay. Percentages show overlap (intersection over union). Only the front sets alignment.',color='#b2c3d1',size=12)
    with Image.open(target) as guide, Image.open(sheet) as photo:
        for i,view in enumerate(VIEWS):
            tile=cell(photo,i)
            actual=silhouette(tile,False)
            reference=silhouette(cell(guide,i),True)
            size=reference.shape[0]
            if i==0:
                matrix=registration(actual,reference)
                report.update(scale=matrix[0,0],offset=matrix[:,2].tolist())
            mask=cv2.warpAffine(actual,matrix,(size,size),flags=cv2.INTER_NEAREST)
            if np.any(mask[[0,-1]]) or np.any(mask[:,[0,-1]]):
                raise ValueError('Measurement window clips a silhouette')
            iou=float(np.sum(mask & reference)/np.sum(mask | reference))
            report['cells'].append(dict(index=i+1,name=view.name,iou=round(iou,5)))
            r,c=divmod(i,5)
            ax=fig.add_axes([.011+.197*c,.452-.418*r,.19,.39])
            ax.imshow(cv2.warpAffine(tile,matrix,(size,size),borderValue=(255,255,255)))
            ax.contour(reference,levels=[.5],colors=['#008d92'],linewidths=1.3)
            ax.text(.04,.96,f'{i+1:02}   {iou:.1%}',va='top',transform=ax.transAxes,
                    color='#16575f',weight='bold',fontsize=11)
            ax.set_axis_off()
    fig.savefig(dest/'outlines.jpg',pil_kwargs={'quality':95})
    (dest/'outlines.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('name')
    source=args.add_mutually_exclusive_group()
    source.add_argument('--description',action='store_true')
    source.add_argument('--generic-clay',action='store_true')
    source.add_argument('--swap',action='store_true')
    source.add_argument('--short-swap',action='store_true')
    source.add_argument('--portrait-swap',action='store_true')
    a=args.parse_args()
    measure(roster([a.name])[0],a.description,a.generic_clay,a.swap,a.short_swap,a.portrait_swap)
