"""Audit private material studies against the preserved head and master UVs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from raster import read
from surface_light import regions, level, lip_distance


def mouth_study(old,new,skin,layout):
    """Compare skin and lip exposure to the same UVs in the neutral material."""
    from perioral_light import common_ev, lateral_ev, mouth_axis
    n = old.shape[1]//4
    if not np.array_equal(old[:,:,3],new[:,:,3]) or not np.array_equal(old[2*n:],new[2*n:]):
        raise ValueError('Mouth coverage or speech strip changed')
    y,x = (np.indices((n,n),dtype='f')+.5)/n
    left,top,w,h = layout['rect']
    def at(a):
        return cv2.remap(a,(x*w+left)*a.shape[1]-.5,(y*h+top)*a.shape[0]-.5,cv2.INTER_LINEAR)
    def stops(a):
        return np.log2((((a[:,:,:3].astype('f')+14.025)/269.025)**2.4)@np.float32([.2126,.7152,.0722]))
    rest = stops(at(skin))
    distance = at(lip_distance())
    # Check every inner texel. The *only* permitted change is one exposure
    # term per column with matching evidence from the surrounding skin.
    diffuse=at(skin)
    votes=[lateral_ev(old[b:b+n,a:a+n],diffuse,distance)
           for b in (0,n) for a in range(0,n*4,n)]
    coeff=common_ev(votes)
    core=distance==0
    axis=mouth_axis(distance)
    report,lip = {},{}
    for i,pose in enumerate(layout['states']):
        y0,x0 = divmod(i,4)
        sl = np.s_[y0*n:y0*n+n,x0*n:x0*n+n]
        a,b = old[sl],new[sl]
        gain=axis[None,:]*coeff[i]*(a[:,:,3]>0)
        expected=(a[core,:3].astype('f')+14.025)*np.exp2(gain[core,None]/2.4)-14.025
        if np.any(np.abs(expected.clip(0,255)-b[core,:3])>.501):
            raise ValueError('Unexplained change inside the outer lip')
        support=core&(a[:,:,3]>127)
        pair=support&support[:,::-1]&(axis>.35)&(axis<.98)
        if pair.any():
            def bias(tile):
                residual=stops(tile)-rest
                return round(float(np.median((residual-residual[:,::-1])[pair])),4)
            pre,post=bias(a),bias(b)
            lip[pose]=dict(beforeEV=pre,afterEV=post,worse=abs(post)>abs(pre),
                           lateralEV=round(float(coeff[i]),4))
        use = (a[:,:,3]>98)&(distance>=8.)
        if not use.any():
            report[pose] = None
            continue
        was,now = (round(float(np.median(abs(stops(t)-rest)[use])),4) for t in (a,b))
        report[pose] = dict(beforeEV=was,afterEV=now,worse=now>was)
    return dict(coverageAndVoiceUnchanged=True,verifiedLipExposure=True,
                innerLipUnchanged=not bool(np.any(coeff)),skinRing=report,lipPair=lip)


def compare(folder):
    meta = json.loads((folder/'asset.json').read_bytes())
    proof = meta['surfaceStudy']
    def fetch(name,rgba=False):
        path = folder/name
        expected = meta['resources'][name]
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Changed resource {path}')
        if rgba:
            with Image.open(path) as image:
                return np.array(image.convert('RGBA'))
        return read(path)
    original = 'surfaces/combined.jpg'
    current = 'surfaces/study-colour.png'
    if proof['baseline'] != meta['resources'][original]:
        raise ValueError('Different baseline')
    before, after = fetch(original), fetch(current)
    support, meter, bridge, ear, *_ = regions()
    left = np.arange(len(bridge))[None,:] < len(bridge)//2
    mask = bridge > .45
    def measure(image):
        ev = level(image)
        offset = np.median(ev[meter > .5])
        ev -= offset
        a, b = [float(np.median(ev[mask & side])) for side in (left, ~left)]
        # Work at full texture resolution for high-frequency contrast.
        area = cv2.resize((support > .8).astype('B'), image.shape[1::-1], interpolation=cv2.INTER_NEAREST) != 0
        y = cv2.cvtColor(image,cv2.COLOR_RGB2GRAY).astype('f')
        fine = (y-cv2.GaussianBlur(y,(0,0),1.2))[area]
        return dict(bridgePairEV=[round(a,4),round(b,4)], differenceEV=round(abs(a-b),4),
                    highBandRms=round(float(np.sqrt(np.mean(fine**2))),4))
    old, new = measure(before), measure(after)
    if new['differenceEV'] > old['differenceEV']:
        raise ValueError('Bridge imbalance increased')
    diff = np.max(np.abs(after.astype('f')-before),axis=-1)
    if diff.max() > 0 and np.mean(diff > 0) > .25:
        raise ValueError('Correction spread well beyond the face')
    unchanged = []
    for side, keep in zip(proof['ears'], [left, ~left]):
        mask0 = (ear > .75)&keep
        count = np.count_nonzero(diff[cv2.resize(mask0.astype('B'), diff.shape[::-1], interpolation=cv2.INTER_NEAREST)>0])
        if not side['accept'] and count:
            raise ValueError('Rejected ear was changed')
        unchanged.append(count==0)
    mouth = None
    if 'labial' in proof:
        layout = meta['lipAtlas']
        mouth = mouth_study(fetch(layout['albedo'],True),fetch(proof['labial'],True),after,layout)
        mouth['sha256'] = meta['resources'][proof['labial']]
    return dict(mesh=meta['resources']['lod0.glb'], study=meta['resources'][current], **proof,mouth=mouth,
                before=old, after=new, earUnchanged=[bool(v) for v in unchanged])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('names',nargs='+')
    p.add_argument('--web',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    opt = p.parse_args()
    out = {}
    for name in opt.names:
        row = out[name] = compare(opt.web/'public/characters'/name)
        print(name,row['before']['differenceEV'],row['after']['differenceEV'],row['earUnchanged'])
    opt.out.parent.mkdir(parents=True,exist_ok=True)
    opt.out.write_text(json.dumps(out,indent=2)+'\n')
