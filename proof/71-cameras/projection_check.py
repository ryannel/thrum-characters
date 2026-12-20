"""Cross-check rendered camera directions and visible foreshortening.

This is a diagnostic on existing sheets. No inferred rotation or solver camera
is used to measure projected pupil distances or the upper ear steps.
"""
import argparse
import json
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from reference import HERE,VIEWS,setup,raw,roster,detect,sha
from turnaround.check import circular_error


def probe(view):
    """Recover the image basis from projected octahedra on all six world axes.
    Each marker is rendered separately, even when two would overlap."""
    tips=np.vstack((np.eye(3),-np.eye(3)))
    triangles=np.array([[a,b,c] for a in (0,3) for b in (1,4) for c in (2,5)])
    objects=[]
    for tip in tips:
        frame=raw([('Marker',100*tip+tips*7,triangles,tips)],
                  view.azimuth,view.elevation,512,128,center=np.zeros(3))
        y,x=np.where(np.any(frame!=[40,50,54],axis=2))
        objects.append([np.mean(x),np.mean(y)])
    axes=np.array(objects)
    image_basis=((axes[:3]-axes[3:])*[1.,-1.]/400.).T
    right,up=image_basis
    x,y,z=np.cross(right,up)
    pose=np.degrees([np.arctan2(x,z),np.arctan2(y,np.hypot(x,z)),np.arctan2(-right[1],up[1])])
    error=circular_error(pose,[view.azimuth,view.elevation,0])
    if np.max(abs(error))>np.degrees(np.arctan2(1.,200.)):
        raise ValueError('Rendered direction disagrees with '+view.name)
    return dict(view=view.name,centresPx=axes.round(4).tolist(),errorDeg=error.round(5).tolist())


def cues(mask,pupils,ear_check,smoothing=1/50):
    """Image distances only. Adjacent verticals compare to the same front.
    Mark each near-frontal ear at the strongest outward step below the temple.
    This cue requires a clear scalp and two unobstructed ear rims."""
    top,bottom=np.where(mask)[0][[0,-1]]
    separation=float(np.ptp(pupils[:,0]))
    centre=float(pupils[:,1].mean())
    if not separation>0 or not top<centre<bottom:
        raise ValueError('Bad front references')
    result=dict(pupilSpanPx=separation,pupilRowPx=centre,crownRowPx=int(top),
                spanOverCrownHeight=separation/(centre-top))
    if ear_check:
        rows=np.arange(top+round(.2*(bottom-top)),top+round(.7*(bottom-top)))
        edges=(-mask.argmax(1),-mask[:,::-1].argmax(1))
        ys=[]
        for edge in edges:
            slope=gaussian_filter1d(edge.astype(float),smoothing*separation,order=1)
            y=rows[np.argmax(slope[rows])]
            if slope[y]<1:
                raise ValueError('No distinct upper ear step')
            ys.append(int(y))
        result.update(earRowsPx=ys,verticalGap=(centre-float(np.mean(ys)))/separation)
    return result


def compare(records):
    front=records['front']
    return {key:(row['verticalGap']-front['verticalGap'] if key in ('above','below')
                 else row['spanOverCrownHeight']/front['spanOverCrownHeight'])
            for key,row in records.items() if key!='front'}


def rendered(parts,pivot,span):
    eyes=next(p[1] for p in parts if p[0]=='Eyes')
    poles=np.array([v[v[:,2].argmax()] for v in np.split(eyes,2)])
    observations={}
    for i in [1,2,8,9,10]:
        view=VIEWS[i-1]
        frame=raw(parts,view.azimuth,view.elevation,480,span,center=pivot)
        mask=np.any(frame!=[40,50,54],axis=2)
        points=(poles-pivot)@view.basis[:2].T*[240/span,-240/span]+240
        observations[view.name]=cues(mask,points,i in (1,9,10))
    return dict(observations=observations,ratios=compare(observations))


def photograph(folder):
    receipt=json.loads((folder/'review.json').read_text())
    sheet=next(path for path in (folder/'sheet.jpg',folder/'sheet.png') if path.exists())
    if sha(sheet)!=receipt['sha256']:
        raise ValueError('Sheet changed')
    indices=[1,2,8,9,10]
    with Image.open(sheet) as im:
        crops=[np.asarray(im.crop(receipt['cells'][i-1]['crop']).convert('RGB')) for i in indices]
    # Only the two 2-D pupil sites are used. Discard the detector's pose output.
    centres=[row.landmarks[[468,473]] for row in detect(crops)]
    values=[np.min(im,axis=2) for im in crops]
    def identify(cutoff,width):
        return {VIEWS[i-1].name:cues(v<cutoff,p,i in (1,9,10),width)
                for i,v,p in zip(indices,values,centres,strict=True)}
    observations=identify(215,1/50)
    variants=[compare(identify(c,w)) for c in (205,215,225) for w in (1/75,1/50,1/30)]
    return dict(sheet=receipt['sha256'],observations=observations,ratios=compare(observations),
                ranges={k:[min(v[k] for v in variants),max(v[k] for v in variants)] for k in variants[0]})


def check(name,markers):
    dest,stamp,parts,pivot,span=setup(name)
    result=dict(clay=stamp['sha'],projectedAxes=markers,rendered=rendered(parts,pivot,span))
    print(name,'projected',result['rendered']['ratios'],flush=True)
    for k,path in [('flat',HERE.parent/'68-ten-view/flat'/name),('original',HERE.parent/'68-ten-view'/name)]:
        if (path/'review.json').exists():
            result[k]=photograph(path)
            print(name,k,result[k]['ratios'],result[k]['ranges'],flush=True)
    (dest/'projection.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('names',nargs='+')
    names=roster(args.parse_args().names)
    markers=[probe(v) for v in VIEWS]
    for name in names:
        check(name,markers)
