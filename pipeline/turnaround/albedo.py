"""One unlit atlas per attempt. Colour and steep-view utility are separate."""
from pathlib import Path
import numpy as np
from capture_light import inspect, landmarks


TEMPLATE=Path(__file__).resolve().parents[2]/'templates'/'head-unlit.txt'
# Use the original first. A second attempt can use its measured gain field.
# These are distinct, named inputs and neither can consume its own output.
ATTEMPTS=('diffuse','balanced')


def audit_pixels(image,review,detect=landmarks):
    """Meter the actual sheet again. Do not trust saved crops or a cleared flag.

    The central face uses paired patches. Other cells use the available
    broad upper silhouette test. At severe pitch this can include a beard
    or a chin, so report its scope and keep unscored views explicit.
    """
    cells=review['cells']
    if list(image.size)!=list(review['size']) or len(cells)!=10:
        raise ValueError('Expected the original five by two sheet')
    flags={}
    existing={}
    current={}
    for i,cell in enumerate(cells,1):
        a,b,c,d=cell['crop']
        if (cell['index']!=i or not 0<=a<c<=image.width or not 0<=b<d<=image.height
                or not a<(i-.5 if i<=5 else i-5.5)*image.width/5<c
                or not b<(.25 if i<=5 else .75)*image.height<d):
            raise ValueError(f'Bad crop or order for cell {i}')
        if i%5!=1 and a<cells[i-2]['crop'][2]:
            raise ValueError('Overlapping capture cells')
        if i>5 and b<cells[i-6]['crop'][3]:
            raise ValueError('Overlapping capture rows')
        meter=inspect(image.crop((a,b,c,d)),'face' if i==1 else 'angle',detect)
        current[i]=meter['cells'][0]
        if cell['light']['flags']:
            existing[i]=cell['light']['flags']
        issues=set(existing.get(i,[])+meter['flags'])
        if cell['heads']!=1:
            issues.add('expected one separated head')
        if issues:
            flags[i]=sorted(issues)
    return dict(front=current[1],existingFlags=existing,flags=flags,
                upperSilhouette={k:v for k,v in current.items() if k!=1})


def eligible(study,calibration):
    """A missing, stale or partial check is never a passing pair."""
    if not study or not calibration or study.get('flags')!={}:
        return False
    if study['existingFlags'] or study['front']['flags'] or calibration['flags']:
        return False
    if not all(study.get(k) and study[k]==calibration.get(k) for k in ('sheet','review')):
        return False
    views=calibration.get('views',{})
    if set(views)!={'above','below'}:
        return False
    for name,row in views.items():
        camera=np.array(row.get('camera',[]),float)
        if (row.get('flags')!=[] or camera.shape!=(6,) or not np.isfinite(camera).all()
                or camera[2]<=0. or (1. if name=='above' else -1.)*camera[4]<=0.):
            return False
    return True
