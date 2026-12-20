"""Compare the two written-identity sheets with both clay guides offline."""
import argparse
import hashlib
import cv2
import numpy as np
from matplotlib.figure import Figure
from PIL import Image

from clay_outlines import cell, registration, silhouette
from description_review import measurements
from guided_comparison import read, summary
from trial import HERE, VIEWS, detect, roster, save, sha


def overlaps(masks, reference):
    matrix=registration(masks[0],reference[0])
    values=[]
    for mask,ref in zip(masks,reference,strict=True):
        fit=cv2.warpAffine(mask,matrix,ref.shape[::-1],flags=cv2.INTER_NEAREST)
        if fit[[0,-1]].any() or fit[:,[0,-1]].any():
            raise ValueError('Silhouette exceeds measurement window')
        values.append(round(float(np.sum(fit & ref)/np.sum(fit | ref)),5))
    return values


def profile_check(masks,reference):
    """Compare facing edges after aligning only the cranium above the eyes.
    For each side match crown height and upper skull widths and centres.
    Measure from brow to just above the chin, omitting the neck entirely.
    """
    from scipy.optimize import minimize_scalar

    def edges(mask):
        first,last=np.where(mask)[0][[0,-1]]
        m=mask[first:last+1]
        return np.column_stack((m.argmax(1),m.shape[1]-1-m[:,::-1].argmax(1)))

    result=[]
    for index in (2,6):
        ref=edges(reference[index])
        src=edges(masks[index])
        h=len(ref)
        crown=np.arange(round(.07*h),round(.40*h))
        face=np.arange(round(.45*h),round(.83*h))
        def projected(scale,rows):
            return scale*np.column_stack([np.interp(rows/scale,np.arange(len(src)),col)
                                          for col in src.T])
        def cost(scale):
            delta=projected(scale,crown)-ref[crown]
            return np.mean((delta-delta.mean())**2)
        ratio=h/len(src)
        scale=minimize_scalar(cost,bounds=(ratio*.8,ratio*1.2),method='bounded').x
        offset=(ref[crown]-projected(scale,crown)).mean()
        side=0 if index==2 else 1
        err=np.abs(projected(scale,face)[:,side]+offset-ref[face,side])
        result.append(dict(panel=index+1,guideHeightPx=h,scale=scale,
                           meanEdgeErrorPx=float(err.mean()),p90EdgeErrorPx=float(np.percentile(err,90))))
    return result


def review(name,swap=False,short_swap=False):
    dest=HERE/('short-swap' if short_swap else 'swap-control' if swap else 'generic-control')/name
    inputs={'fitted':HERE/name/'target.jpg','generic':HERE/'generic/target.jpg'}
    folders={'fitted':HERE/'description'/name,'generic':HERE/'generic-control'/name}
    if swap or short_swap:
        folders['swap']=HERE/'swap-control'/name
    if short_swap:
        folders['short']=dest
    records={k:read(folder/'sheet.json') for k,folder in folders.items()}
    for field in ('model','config','size'):
        if any(rec[field]!=records['generic'][field] for rec in records.values()):
            raise ValueError('Different '+field)
    if records['fitted']['prompt']!=records['generic']['prompt']:
        raise ValueError('Different control prompts')
    report=dict(promptSHA256=hashlib.sha256(records['generic']['prompt'].encode()).hexdigest(),
                model=records['generic']['model'],config=records['generic']['config'],
                views=[v.name for v in VIEWS])
    frames={}
    for key,file in [('swap','swap-prompt.txt'),('short','short-swap-prompt.txt')]:
        if key not in records:
            continue
        if records[key]['prompt']!=(HERE/file).read_text().strip():
            raise ValueError('Different swap prompt')
        report[key+'PromptSHA256']=hashlib.sha256(records[key]['prompt'].encode()).hexdigest()
    guides={}
    slots=[0,1,2,6,8]
    for key,path in inputs.items():
        with Image.open(path) as im:
            guides[key]=[silhouette(cell(im,i),True) for i in range(len(VIEWS))]
            frames[key+'Clay']=[cell(im,i) for i in slots]
    for key,folder in folders.items():
        rec=records[key]
        angles=read(folder/'angles.json')
        path=next(p for p in (folder/'sheet.jpg',folder/'sheet.png') if p.exists())
        guide=inputs['fitted' if key=='fitted' else 'generic']
        if not sha(path)==rec['sha256']==angles['sheet'] or rec['inputs']!={'target.jpg':sha(guide)}:
            raise ValueError('Unexpected sheet or reference')
        with Image.open(path) as im:
            masks=[silhouette(cell(im,i),False) for i in range(len(VIEWS))]
            frames[key]=[cell(im,i) for i in slots]
        values={k:overlaps(masks,ref) for k,ref in guides.items()}
        report[key]=dict(summary(angles),guide=sha(guide),outlineIoU=values)
        if swap or short_swap:
            report[key]['profilesAfterCrownAlignment']={k:profile_check(masks,ref)
                                                        for k,ref in guides.items()}
        print(key,values)
    order=['genericClay','generic','swap','fitted'] if swap else ['fittedClay','fitted','generic','genericClay']
    if short_swap:
        order=['genericClay','swap','short','generic']
    observations=detect([frames[k][0] for k in order])
    report['frontRatiosToCrownChinHeight']={
        k:measurements(frames[k][0],obs,k.endswith('Clay')) if obs else None
        for k,obs in zip(order,observations,strict=True)}
    save(dest/'comparison.json',report)
    fig=Figure(figsize=(15,11.9),dpi=125,facecolor='#101d2a')
    title='Same generic clay, new character swap prompt' if swap else 'Same written prompt, different clay guides'
    if short_swap:
        title='Character swap with the same generic clay'
    fig.text(.025,.948,f'{name.capitalize()}    /    {title}',
             color='white',weight='bold',size=19)
    for j,title in enumerate(['Front','Three-quarter','Left-facing','Right-facing','From above']):
        fig.text(.216+j*.173,.896,title,ha='center',color='#b2c3d1',size=13)
    labels=['Stock clay','Previous','Swap','Fitted guide¹'] if swap else ['Fitted clay','Previous','New','Generic clay']
    if short_swap:
        labels=['Stock clay','Long swap','Short swap','Original¹']
    for i,k in enumerate(order):
        y=.66-i*.206
        fig.text(.017,y+.096,labels[i],va='center',color='#83e5d1' if i==2 else 'white',weight='bold',size=13)
        for j,rgb in enumerate(frames[k]):
            ax=fig.add_axes([.133+j*.173,y,.166,.196])
            ax.imshow(rgb,interpolation='lanczos')
            ax.set_axis_off()
    note=('¹ The last row shows the original description with a fitted head for context. No portrait was sent in any of these requests.'
          if swap else 'Each output sits next to its guide. Both requests used a single clay sheet and no portrait.')
    if short_swap:
        note='¹ The original prompt asked for the camera angles alone. All three generations used the same generic clay sheet and no portrait.'
    fig.text(.025,.013,note,
             color='#b2c3d1',size=11)
    fig.savefig(dest/'comparison.jpg',pil_kwargs={'quality':95})


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('name')
    mode=args.add_mutually_exclusive_group()
    mode.add_argument('--swap',action='store_true')
    mode.add_argument('--short-swap',action='store_true')
    a=args.parse_args()
    review(roster([a.name])[0],a.swap,a.short_swap)
