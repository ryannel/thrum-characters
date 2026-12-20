"""Compare existing colour sheets to the requested poses. Offline only."""
import argparse
import json
import numpy as np
from matplotlib.figure import Figure
from PIL import Image
from projection_check import photograph
from reference import HERE, VIEWS, roster, sha, setup, raw
from turnaround.check import circular_error

SLOTS = [(2, 0, 'Nose left'), (8, 0, 'Nose right'),
         (9, 1, 'From above'), (10, 1, 'From below')]


def read(path):
    return json.loads(path.read_text())


def group(folder, measurements):
    review = read(folder/'review.json')
    sheet = next(p for p in (folder/'sheet.jpg',folder/'sheet.png') if p.exists())
    angles = read(measurements)
    if not sha(sheet) == review['sha256'] == angles['sheet']:
        raise ValueError('Mismatched angle report or sheet')
    poses = []
    with Image.open(sheet) as im:
        for i,axis,_ in SLOTS:
            cell = angles['cells'][i-1]
            if cell['index'] != i or cell['name'] != VIEWS[i-1].name:
                raise ValueError('Incorrect camera order')
            frame = im.crop(review['cells'][i-1]['crop'])
            poses.append((frame, cell['templateRelativeDeg'][axis]))
    return angles,poses


def summary(angles):
    rows = []
    for i,axis,_ in SLOTS:
        cell = angles['cells'][i-1]
        rows.append(dict(panel=i, template=abs(cell['errorDeg'][1][axis]),
                         detector=abs(cell['errorDeg'][0][axis])))
    return dict(sheet=angles['sheet'], absoluteErrorDeg=rows,
                meanErrorDeg={k:round(float(np.mean([r[k] for r in rows])),4)
                              for k in ('template','detector')})


def compare(name,clay_camera=False):
    guided = HERE/'guided'/name
    first = HERE.parent/'68-ten-view/flat'/name
    old,a = group(first,HERE/name/'flat.json')
    new,b = group(guided,guided/'angles.json')
    if new['inputs'] != {**old['inputs'],'guide.png':sha(HERE/'guide.png')}:
        raise ValueError('Different reference or guide')
    destination = HERE/'clay-camera'/name if clay_camera else guided
    projection = photograph(destination)
    (destination/'projection.json').write_text(json.dumps(projection,indent=2,allow_nan=False)+'\n')
    _,stamp,parts,pivot,span = setup(name)
    baseline = read(HERE/name/'projection.json')
    if baseline['flat']['sheet'] != old['sheet']:
        raise ValueError('Frontal measurement came from another sheet')
    # Keep one scale for the clay renders and a common window for the photographs.
    observations=[baseline['flat'],projection]
    record = dict(previous=summary(old),guided=summary(new),clay=stamp['sha'])
    rows=[(a,'Previous','Flat sheet'),(b,'New','Camera guide')]
    if clay_camera:
        latest,c = group(destination,destination/'angles.json')
        if latest['inputs']!={**old['inputs'],'target.jpg':sha(HERE/name/'target.jpg')}:
            raise ValueError('Different identity or clay sheet')
        if read(HERE/name/'reference.json')['input']!=stamp['sha']:
            raise ValueError('Different clay head')
        diagram=read(guided/'projection.json')
        if diagram['sheet']!=new['sheet']:
            raise ValueError('Different diagram trial')
        observations.append(diagram)
        record['clayCamera']=summary(latest)
        rows=[(a,'Flat','Camera text'),(b,'Diagram','Camera map'),(c,'New','Clay poses')]
    eye = next(p[1] for p in parts if p[0]=='Eyes')
    poles = [v[v[:,2].argmax()] for v in np.split(eye,2)]
    frontal = np.mean([s['observations']['front']['pupilSpanPx'] for s in observations])
    half = max(1352,span*frontal/np.ptp(np.array(poles)[:,0]))
    (destination/'comparison.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    target = []
    for i,axis,_ in SLOTS:
        view = VIEWS[i-1]
        frame = raw(parts,view.azimuth,view.elevation,540,span,center=pivot)
        target.append((frame,circular_error([view.azimuth,view.elevation][axis],0)))

    paper,white,muted,mint = '#101d2a','#f0f5f8','#b2c3d1','#83e5d1'
    photos=len(rows)
    height=1180+327*(photos-2)
    fig = Figure(figsize=(15,height/100),dpi=122,facecolor=paper)
    def label(x,y,text,size,color=white,weight='normal',align='left'):
        fig.text(x/1500,1-y/height,text,fontsize=size,color=color,
                 fontweight=weight,ha=align,va='center',family='DejaVu Sans')
    label(38,44,f'{name.capitalize()}    /    Turnaround comparison',22,weight='bold')
    label(1466,44,'FOUR VIEWS     /     PRIMARY ROTATION',12,mint,'bold','right')
    for col,(slot,_,title) in enumerate(SLOTS):
        x=262+305*col
        label(x+143,109,f'{slot:02}   ·   {title}',14,white,'bold','center')
    for j,(items,title,note) in enumerate(rows+[(target,'Target','Local 3D render')]):
        y=146+327*j
        color=mint if j==photos-1 else white
        label(38,y+118,title,20,color,'bold')
        label(38,y+155,note,14,muted)
        for k,(frame,angle) in enumerate(items):
            x=262+305*k
            ax=fig.add_axes([x/1500,1-(y+272)/height,286/1500,272/height])
            ax.set_facecolor('white' if j<photos else '#283236')
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if j<photos:
                w,h=frame.size
                ax.imshow(frame,extent=(-w/2,w/2,-h/2,h/2),interpolation='lanczos')
                ax.set_ylim(-half,half)
                ax.set_xlim(-half*286/272,half*286/272)
            else:
                ax.imshow(frame,extent=(-1,1,-1,1),interpolation='lanczos')
                ax.set_xlim(-286/272,286/272)
            prefix='≈ ' if j<photos else ''
            label(x+143,y+295,prefix+f'{angle:+.1f}°'.replace('.0°','°'),15,color,'bold','center')
    label(38,height-24,'Colour angles are estimates relative to the front of each sheet. The bottom row uses fixed cameras on the same clay head.',13,muted)
    fig.savefig(destination/'comparison.jpg',pil_kwargs={'quality':95})
    print(json.dumps(record,indent=2))


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('name')
    args.add_argument('--clay-camera',action='store_true')
    a=args.parse_args()
    compare(roster([a.name])[0],a.clay_camera)
