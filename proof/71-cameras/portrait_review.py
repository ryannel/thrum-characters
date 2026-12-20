"""Compare portrait and written swap trials on the same generic template. Offline."""
import argparse
import numpy as np
from matplotlib.figure import Figure
from PIL import Image

from clay_outlines import cell,silhouette
from generic_review import profile_check
from guided_comparison import read,summary
from trial import HERE,ROOT,roster,detect,sha,save,portrait_prompt


def aligned(points):
    # Translation and uniform scale only. No rotation or warp.
    eyes=points[[33,133,362,263]].mean(0)
    span=points[152,1]-eyes[1]
    return (points-eyes)/span,eyes,span


def review(name):
    dest=HERE/'portrait-swap'/name
    front=ROOT/'sources'/name/'front.png'
    guide=HERE/'generic/target.jpg'
    inputs={'target.jpg':sha(guide)}
    with Image.open(front) as im:
        portraits=[np.asarray(im.convert('RGB'))]
    with Image.open(guide) as im:
        clay=[silhouette(cell(im,i),True) for i in range(10)]
    report={'front':sha(front),'guide':sha(guide)}
    folders=['portrait-swap']
    if (HERE/'short-swap'/name/'sheet.json').exists():
        folders.insert(0,'short-swap')
    for folder in folders:
        source=HERE/folder/name
        rec=read(source/'sheet.json')
        checks=read(source/'review.json')
        angles=read(source/'angles.json')
        sheet=next(f for f in (source/'sheet.jpg',source/'sheet.png') if f.exists())
        expected={'front.png':sha(front),**inputs} if source==dest else inputs
        prompt=portrait_prompt(name) if source==dest else (HERE/(folder+'-prompt.txt')).read_text().strip()
        if (rec['inputs']!=expected or rec['prompt']!=prompt
                or not sha(sheet)==rec['sha256']==angles['sheet']==checks['sha256']):
            raise ValueError('Different capture or inputs')
        with Image.open(sheet) as im:
            portraits.append(np.asarray(im.crop(checks['cells'][0]['crop']).convert('RGB')))
            masks=[silhouette(cell(im,i),False) for i in range(10)]
        report[folder]=summary(angles)
        report[folder]['profilesAfterCrownAlignment']=profile_check(masks,clay)
    obs=detect(portraits)
    anchors=[33,133,362,263,1,98,327,61,291,0,17,234,454,172,397]
    ref=aligned(obs[0].landmarks)[0]
    columns=len(portraits)
    fig=Figure(figsize=(5*columns,6.6),dpi=124,facecolor='#101d2a')
    fig.text(.025,.92,f'{name.capitalize()}    /    Front comparison',color='white',weight='bold',size=19)
    labels={'source':'Source portrait','short-swap':'Written swap','portrait-swap':'Two-image swap'}
    for i,(rgb,row,key) in enumerate(zip(portraits,obs,['source']+folders,strict=True)):
        p,(x,y),h=aligned(row.landmarks)
        offsets=np.linalg.norm((p-ref)[anchors],axis=1)
        report.setdefault(key,{})['front']={
            'landmarkIndices':anchors,'meanDistanceOverEyeChin':float(offsets.mean()),
            'offsetsOverEyeChin':offsets.round(5).tolist(),
            'outerEyeSpan':float(p[263,0]-p[33,0]),'mouthWidth':float(p[291,0]-p[61,0]),
            'cheekWidth':float(p[454,0]-p[234,0]),'jawWidth':float(p[397,0]-p[172,0])}
        ax=fig.add_axes([(.06+.978*i)/columns,.092,.93/columns,.715])
        ax.imshow(rgb,interpolation='lanczos')
        ax.set_xlim(x-h,x+h)
        ax.set_ylim(y+1.105*h,y-.925*h)
        ax.set_axis_off()
        ax.set_title(labels[key],fontsize=14,color='#83e5d1' if key=='portrait-swap' else 'white',weight='bold',pad=10)
    fig.text(.025,.034,'Centred on the eyes at equal eye-to-chin height. Generic MakeHuman camera guide.',
             size=12,color='#b2c3d1')
    save(dest/'comparison.json',report)
    fig.savefig(dest/'comparison.jpg',pil_kwargs={'quality':95})


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('name')
    review(roster([args.parse_args().name])[0])
