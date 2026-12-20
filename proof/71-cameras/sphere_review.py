"""Local comparison of identical character descriptions with different camera cues."""
import argparse
import numpy as np
from matplotlib.figure import Figure
from PIL import Image

from description_review import measurements
from guided_comparison import read, summary
from projection_check import photograph, cues
from trial import HERE, detect, roster, save, sha, spheres


def review(name):
    dest=HERE/'sphere-control'/name
    with Image.open(HERE/'spheres.png') as im:
        report={'maxMarkerErrorsPx':spheres.check(im)}
    original=read(HERE/'generic-control'/name/'sheet.json')
    columns=[(1,0,'Front'),(2,0,'Nose left'),(8,0,'Nose right'),(9,1,'From above'),(10,1,'From below')]
    rows=[('description','Fitted clay',HERE/name/'target.jpg'),
          ('generic-control','Generic clay',HERE/'generic/target.jpg'),
          ('sphere-control','Spheres',HERE/'spheres.png')]
    fig=Figure(figsize=(15,10.4),dpi=125,facecolor='#101d2a')
    fig.text(.017,.95,f'{name.capitalize()}    /    Same written character, three camera guides',
             color='white',weight='bold',size=19)
    for j,(_,_,label) in enumerate(columns):
        fig.text(.217+j*.173,.89,label,ha='center',color='#b2c3d1',size=13)
    for i,(folder,label,guide) in enumerate(rows):
        root=HERE/folder/name
        rec=read(root/'sheet.json')
        angles=read(root/'angles.json')
        checks=read(root/'review.json')
        expected=spheres.instruction(original['prompt']) if root==dest else original['prompt']
        path=next(p for p in (root/'sheet.jpg',root/'sheet.png') if p.exists())
        if (rec['prompt']!=expected or rec['inputs']!={guide.name:sha(guide)}
                or not sha(path)==rec['sha256']==angles['sheet']==checks['sha256']
                or any(rec[k]!=original[k] for k in ('model','config'))):
            raise ValueError('Mismatched inputs or capture')
        with Image.open(path) as sheet:
            frames=[np.asarray(sheet.crop(checks['cells'][slot-1]['crop']).convert('RGB'))
                    for slot,_,_ in columns]
        obs=detect(frames[:1])[0]
        data=report[folder]=summary(angles)
        data['frontRatiosToCrownChinHeight']=measurements(frames[0],obs,False)
        y=.62-i*.283
        color='#83e5d1' if root==dest else 'white'
        fig.text(.015,y+.11,label,va='center',color=color,weight='bold',size=13)
        for j,(rgb,(slot,axis,_)) in enumerate(zip(frames,columns)):
            ax=fig.add_axes([.134+j*.173,y,.166,.237])
            ax.imshow(rgb,interpolation='lanczos')
            ax.set_axis_off()
            angle=angles['cells'][slot-1]['templateRelativeDeg'][axis]
            fig.text(.217+j*.173,y-.019,f'{angle:+.1f}°' if j else 'Reference',
                     color=color,ha='center',size=12)
    fig.text(.015,.009,'Estimates relative to each sheet’s front. The intended turns are ±45° horizontally and ±30° vertically.',
             color='#b2c3d1',size=11)
    save(dest/'comparison.json',report)
    fig.savefig(dest/'comparison.jpg',pil_kwargs={'quality':95})
    try:
        projection=photograph(dest)
    except ValueError as exc:
        if str(exc)!='No distinct upper ear step':
            raise
        # A failed ear-rim sensitivity check invalidates the elevation cue.
        # Keep only horizontal foreshortening from the front and both turns.
        sites=detect(frames[:3])
        values=[cues(rgb.min(2)<215,obs.landmarks[[468,473]],False)
                for rgb,obs in zip(frames[:3],sites,strict=True)]
        projection=dict(sheet=rec['sha256'],verticalUnavailable=str(exc),
                        observations=dict(zip(['front','left45','right45'],values)),
                        ratios={k:r['spanOverCrownHeight']/values[0]['spanOverCrownHeight']
                                for k,r in zip(['left45','right45'],values[1:])})
    save(dest/'projection.json',projection)


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('name')
    review(roster([args.parse_args().name])[0])
