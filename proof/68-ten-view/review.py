"""Read-only assessment of the source sheet. Extract lossless crops for inspection."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from capture import HERE, references, sha, roster
from capture_light import inspect, landmarks


def gaps(density,n):
    cuts=[0]
    for i in range(1,n):
        target=round(i*len(density)/n)
        near=np.flatnonzero(density<.001)
        short=near[abs(near-target)<.32*len(density)/n]
        if len(short):
            runs=np.split(short,np.flatnonzero(np.diff(short)>1)+1)
            target=int(np.median(max(runs,key=len)))
        cuts.append(target)
    return cuts+[len(density)]


def review(name,flat=False,*,folder=None,guide=None,description_only=False,text_only=False,conditioned=None):
    if folder is None:
        folder=(HERE/'flat' if flat else HERE)/name
    path=next(p for p in (folder/'sheet.png',folder/'sheet.jpg') if p.exists())
    rec=json.loads((folder/'sheet.json').read_text())
    inputs={p.name:sha(p) for p in references(name,guide,description_only=description_only,
                                             text_only=text_only,conditioned=conditioned)}
    if sha(path)!=rec['sha256'] or rec['inputs']!=inputs:
        raise ValueError('Sheet or reference has changed.')
    sheet=Image.open(path).convert('RGB')
    preview=sheet.copy()
    preview.thumbnail((2000,1100),Image.Resampling.LANCZOS)
    preview.save(folder/'preview.jpg',quality=95)
    mask=np.min(np.asarray(sheet),axis=2)<215
    rows=gaps(mask.mean(axis=1),2)
    result={'sha256':rec['sha256'],'size':sheet.size,'cells':[]}
    for top,bottom in zip(rows,rows[1:]):
        cols=gaps(mask[top:bottom].mean(axis=0),5)
        for left,right in zip(cols,cols[1:]):
            i=len(result['cells'])+1
            box=(left,top,right,bottom)
            tile=sheet.crop(box)
            tile.save(folder/f'cell-{i:02}.png',compress_level=2)
            m=mask[top:bottom,left:right]
            n,_,stats,_=cv2.connectedComponentsWithStats(m.astype('uint8'))
            blob=stats[1:][stats[1:,4]>.03*m.size]
            info=inspect(tile,'face' if i==1 else 'angle',landmarks)
            result['cells'].append(dict(index=i,crop=box,heads=len(blob),boxes=blob.tolist(),
                clipped=bool(m[[0,-1]].any() or m[:,[0,-1]].any()),light=info))
            print(i,blob.tolist(),info['flags'],flush=True)
    (folder/'review.json').write_text(json.dumps(result,indent=2)+'\n')
    return result

if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('name')
    args.add_argument('--flat',action='store_true')
    opts=args.parse_args()
    review(roster([opts.name])[0],opts.flat)
