"""Analyse the submitted colour pixels before authorising any field requests."""
from hashlib import sha256
import json
import cv2
import numpy as np
from PIL import Image
from banana import sha
from capture_light import inspect, landmarks
from clay.anchors import coordinates
from clay.observations import DENSE, checked
from .albedo import audit_pixels
from .capture import plate, check, read, save
from .check import detect, evaluate, assess
from . import scaled_recipe


def cuts(density,count):
    boundaries = [0]
    for i in range(1,count):
        center = round(i*len(density)/count)
        clear = np.flatnonzero(density<.001)
        close = clear[abs(clear-center)<.32*len(density)/count]
        if len(close):
            strips = np.split(close,np.where(np.diff(close)>1)[0]+1)
            center = int(np.median(max(strips,key=len)))
        boundaries.append(center)
    return boundaries+[len(density)]


def separate(sheet):
    mask = sheet.min(2)<215
    rows = cuts(mask.mean(1),2)
    cells = []
    for top,bottom in zip(rows,rows[1:]):
        cols = cuts(mask[top:bottom].mean(0),5)
        for left,right in zip(cols,cols[1:]):
            m = mask[top:bottom,left:right]
            _,_,stats,_ = cv2.connectedComponentsWithStats(m.astype('uint8'))
            blob = stats[1:][stats[1:,4]>.03*m.size]
            rgb = sheet[top:bottom,left:right]
            light = inspect(Image.fromarray(rgb),'angle' if cells else 'face',landmarks)
            cells.append(dict(index=len(cells)+1, crop=[left,top,right,bottom],
                              heads=len(blob),boxes=blob.tolist(),
                              clipped=bool(m[[0,-1]].any() or m[:,[0,-1]].any()),light=light))
    return cells


def identity(portrait,base,span):
    """Iris-normalized 2-D landmarks, independent of the final sculpt."""
    with Image.open(portrait) as im:
        original = np.array(landmarks(np.array(im.convert('RGB'))))
    if original.shape!=(478,2):
        raise ValueError('Expected a frontal portrait with both irises')
    p,_,_ = coordinates(original,span)
    q,_,_ = coordinates(base,span)
    sites = [33,133,362,263,159,145,386,374,70,300,6,4,2,98,327,0,13,14,17,61,291,152]
    e = np.linalg.norm(q[sites]-p[sites],axis=1)
    return dict(sites=sites,offsets=(q[sites]-p[sites]).round(4).tolist(),
                medianMm=float(np.median(e)),p95Mm=float(np.percentile(e,95)))


def checked_colour(src,portrait):
    """Derived skin passes must also verify the original model submission."""
    if (src.parent/'generated').is_dir():
        from .skin_atlas import verify
        return verify(src,portrait)
    return check(src,'sheet',portrait)


def review(folder,portrait,recipe):
    recipe = scaled_recipe(recipe)
    src = plate(folder)
    checked_colour(src,portrait)
    with Image.open(src) as im:
        pic = im.convert('RGB')
    preview = pic.copy()
    preview.thumbnail((2000,1100),Image.Resampling.LANCZOS)
    preview.save(folder/'preview.jpg',quality=95)
    image = np.asarray(pic)
    cells = separate(image)
    record = dict(sha256=sha(src),portrait=sha(portrait),size=list(pic.size),cells=cells)
    crops = [image[b:d,a:c] for a,b,c,d in (cell['crop'] for cell in cells)]
    blockers = [str(c['index'])+' lighting or separation' for c in cells
                if c['heads']!=1 or c['light']['flags']]
    if all(c['heads']==1 for c in cells):
        det = detect(crops)
        if det[0] is not None:
            top = np.where(crops[0].min(2)<215)[0].min()
            angles = assess(evaluate(det,recipe,top),crops,record)
            for cell in angles['cells']:
                if cell['name'] in ('above','below'):
                    # The older diagnostic is for a 30-degree pole. Preserve
                    # its measurements but mark that distinct request.
                    cell['legacyTargetDeg'] = cell.pop('targetDeg')
                for flag in cell['flags']:
                    if flag not in ('azimuth outside tolerance','elevation outside tolerance','roll outside tolerance','lighting'):
                        blockers.append(cell['name']+' '+flag)
                if cell['name'] in ('left45','right45') and 'detectorRelativeDeg' in cell:
                    if cell['detectorRelativeDeg'][0]*(1 if cell['name']=='left45' else -1)<=0:
                        blockers.append(cell['name']+' repeated front or wrong direction')
            record['poseDiagnostics'] = angles
            record['landmarks'] = identity(portrait,det[0].landmarks,recipe['pupilSpanMm'])
        else:
            blockers.append('no frontal landmarks')
        hashes = [sha256(cv2.resize(c,(128,128),interpolation=cv2.INTER_AREA).tobytes()).hexdigest()
                  for c in crops]
        if len(set(hashes))!=len(hashes):
            blockers.append('repeated view')
    record['blocked'] = blockers
    file = folder/'review.json'
    save(file,record)
    print('Blocked',blockers,'review',sha(file),flush=True)
    return record


def approved(folder,portrait,digest,*,legacy=False):
    """The review digest records the visual choice. Re-meter immutable pixels."""
    src = plate(folder)
    report = folder/'review.json'
    if not digest or sha(report)!=digest:
        raise ValueError('Supply the exact reviewed colour report SHA-256')
    record = read(report)
    if record.get('blocked'):
        raise ValueError('Blocked colour review')
    if legacy:
        checked(src,portrait)
    else:
        checked_colour(src,portrait)
        rows = record.get('poseDiagnostics',{}).get('cells',())
        if (record.get('portrait')!=sha(portrait) or record.get('blocked')!=[]
                or not record.get('landmarks',{}).get('sites')
                or tuple(row.get('name') for row in rows)!=tuple(DENSE)):
            raise ValueError('Blocked or incomplete colour review')
    if record.get('sha256')!=sha(src) or len(record['cells'])!=len(DENSE):
        raise ValueError('Different plate or incomplete review')
    if (folder/'geometry-only.json').exists():
        raise ValueError('Historical geometry-only sheet cannot supply new captures')
    with Image.open(src) as im:
        if audit_pixels(im,record)['flags']:
            raise ValueError('Source light or head separation failed')
    return src
