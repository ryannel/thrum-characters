"""Compare two captures using the same clay rotations. Local files only."""
import argparse
import json

import numpy as np
from matplotlib.figure import Figure
from PIL import Image

from clay_outlines import cell, silhouette
from guided_comparison import read, summary
from projection_check import photograph
from trial import HERE, detect, roster, save, sha


def measurements(rgb, observation, clay):
    p=observation.landmarks
    crown=np.where(silhouette(rgb,clay))[0].min()
    height=p[152,1]-crown
    eyes=p[[33,133,362,263],1].mean()
    return {k:round(float(v/height),4) for k,v in {
        'outerEyeSpan':abs(p[33,0]-p[263,0]),
        'cheekWidth':abs(p[234,0]-p[454,0]),
        'jawWidth':abs(p[172,0]-p[397,0]),
        'mouthWidth':abs(p[61,0]-p[291,0]),
        'eyeLineToChin':p[152,1]-eyes,
        'eyeLineToNoseTip':p[1,1]-eyes,
    }.items()}


def review(name):
    dest=HERE/'description'/name
    guide=HERE/name/'target.jpg'
    report={'target':sha(guide)}
    images=[]
    labels=['Clay input','Photo + clay','Text + clay']
    keys=['clay','photo','description']
    slots=[1,2,3,9,10]
    with Image.open(guide) as im:
        images.append([cell(im,i-1) for i in slots])
    for folder,key in [(HERE/'clay-camera'/name,'photo'),(dest,'description')]:
        angles=read(folder/'angles.json')
        rec=read(folder/'review.json')
        path=next(f for f in (folder/'sheet.jpg',folder/'sheet.png') if f.exists())
        if not sha(path)==angles['sheet']==rec['sha256'] or angles['inputs']['target.jpg']!=sha(guide):
            raise ValueError('Different captures or camera reference')
        expected={'target.jpg','front.png'} if key=='photo' else {'target.jpg'}
        if set(angles['inputs'])!=expected:
            raise ValueError('Unexpected identity inputs')
        with Image.open(path) as im:
            images.append([np.asarray(im.crop(rec['cells'][i-1]['crop']).convert('RGB')) for i in slots])
        report[key]=summary(angles)
    fronts=[row[0] for row in images]
    observations=detect(fronts)
    report['frontRatiosToCrownChinHeight']={
        k:measurements(rgb,obs,k=='clay') if obs else None
        for k,rgb,obs in zip(keys,fronts,observations,strict=True)}
    save(dest/'comparison.json',report)
    print(json.dumps(report['frontRatiosToCrownChinHeight'],indent=2))
    fig=Figure(figsize=(15,9),dpi=125,facecolor='#101d2a')
    fig.text(.02,.94,f'{name.capitalize()}    /    Same camera reference, two identity prompts',
             color='white',weight='bold',size=19)
    for j,title in enumerate(['Front','Nose left','Profile','From above','From below']):
        fig.text(.2+j*.176,.88,title,ha='center',color='#b2c3d1',size=13)
    for i,frames in enumerate(images):
        y=.592-i*.272
        fig.text(.012,y+.13,labels[i],va='center',color='white',weight='bold',size=12)
        for j,rgb in enumerate(frames):
            ax=fig.add_axes([.112+j*.176,y,.17,.26])
            ax.imshow(rgb)
            ax.set_axis_off()
    fig.text(.02,.015,'Individual panels fitted to the display. See the outline check for fixed-scale comparisons.',
             color='#b2c3d1',size=11)
    fig.savefig(dest/'comparison.jpg',pil_kwargs={'quality':95})
    save(dest/'projection.json',photograph(dest))


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('name')
    review(roster([args.parse_args().name])[0])
