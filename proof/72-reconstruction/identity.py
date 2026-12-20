"""Front appearance audit across original, guide, swap and live renders.

The images have different lenses and light. Align the measured pupils with a
planar rigid transform and ONE scale. Never warp a face to make a plate.
"""
from pathlib import Path
import argparse
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from prepare import CACHE,HERE,ROOT,roster,sha
from trial import save,detect
from clay_outlines import cell


def align(points):
    centre=points[[468,473]].mean(0)
    axis=points[473]-points[468]
    length=np.linalg.norm(axis)
    axis=axis/length
    A=np.array([axis,[-axis[1],axis[0]]])/length
    return np.c_[A,-A@centre]


def plate(pics,points,keys,path):
    width=416
    height=528
    strip=Image.new('RGB',(16+(width+12)*len(keys),height+72),'#132127')
    label=ImageDraw.Draw(strip)
    for i,(k,title) in enumerate(keys):
        left=14+(width+12)*i
        M=align(points[k])*(width/2.87)
        M[:,2]+=[width/2,height*.426]
        rgb=cv2.warpAffine(pics[k],M,(width,height),flags=cv2.INTER_CUBIC,borderValue=(22,36,43))
        strip.paste(Image.fromarray(rgb),(left,54))
        label.text((left+1,15),title,font=ImageFont.load_default(size=24),fill='#a0e9da' if i==len(keys)-1 else '#f7f3ed')
    strip.save(path,quality=96,subsampling=0)


def features(p):
    p=p@align(p)[:,:2].T+align(p)[:,2]
    result={k:p[b,0]-p[a,0] for k,(a,b) in dict(outerEyes=(33,263),temples=(127,356),
             cheek=(234,454),jaw=(172,397),lowerJaw=(149,378),nose=(98,327),mouth=(61,291)).items()}
    result.update(chin=p[152,1],seam=p[13,1],aperture=np.mean(p[[145,374],1]-p[[159,386],1]),
                  lipHeight=p[17,1]-p[0,1],smile=p[13,1]-p[[61,291],1].mean(),
                  irisPosition=p[[145,374,159,386],1].mean(),canthalTilt=(p[[133,362],1]-p[[33,263],1]).mean())
    return result


def compare(name):
    w=CACHE/name
    source=ROOT/'sources'/name
    folder=HERE/name
    paths=dict(guide=HERE.parent/'71-cameras/generic/target.jpg',concept=source/'concept.png',
               source=source/'front.png',independent=HERE.parent/'68-ten-view/flat'/name/'cell-01.png',
               earlier=HERE.parent/'71-cameras/portrait-swap'/name/'cell-01.png',
               unlit=folder/'cell-01.png',first=w/'swap_fit/review/front.jpg',
               flat=w/'review/flat.jpg',studio=w/'review/front.jpg')
    pics={}
    for k,path in paths.items():
        if not path.is_file() and k=='independent':continue
        with Image.open(path) as im:
            pics[k]=cell(im,0) if k=='guide' else np.asarray(im.convert('RGB'))
    # Vary uniform framing to expose detector sensitivity rather than
    # reporting false precision from one crop.
    frames=[0,.03,.075,.12]
    tests=[]
    for f in frames:
        for pic in pics.values():
            a,b=np.rint(np.array(pic.shape[:2])*f).astype(int)
            tests.append(cv2.copyMakeBorder(pic,a,a,b,b,cv2.BORDER_REPLICATE))
    readings=detect(tests)
    report=dict(units='Fraction of observed pupil distance. One rigid alignment with uniform scale.',
                uncertainty='Median and range over four border sizes. Different lens and illumination.',
                frames=frames,files={},measures={})
    points={}
    for j,k in enumerate(pics):
        obs=readings[j::len(pics)]
        points[k]=obs[0].landmarks
        attempts=[features(o.landmarks) for o in obs if o]
        report['files'][k]=dict(sha256=sha(paths[k]),samples=len(attempts))
        values=report['measures'][k]={}
        for feature in attempts[0]:
            seq=[o[feature] for o in attempts]
            values[feature]=dict(median=float(np.median(seq)),low=float(np.min(seq)),high=float(np.max(seq)))
        print(name,k,*(round(values[f]['median']*100,1) for f in ['temples','cheek','jaw','lowerJaw','chin','smile']))
    plate(pics,points,[('concept','Chosen portrait'),('source','Front input'),('guide','Clay guide'),
                       ('unlit','New swap'),('first','First 3D pass')],folder/'identity.jpg')
    plate(pics,points,[('concept','Chosen portrait'),('unlit','New swap'),('first','First 3D pass'),
                       ('studio','Current 3D pass')],folder/'likeness.jpg')
    save(folder/'identity.json',report)


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('names',nargs='+')
    for n in roster(args.parse_args().names):
        compare(n)
