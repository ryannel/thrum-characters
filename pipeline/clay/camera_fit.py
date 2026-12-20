"""Calibrate direct turnarounds in the original portrait's coordinate frame."""
import cv2
import numpy as np
from banana import sha
from .observations import Panel,component
from .anchors import coordinates
from .project import Camera


def original(folder,meta):
    path = folder/'portrait.npz'
    if (sha(path)!=meta['portrait']['sha256'] or 'guide' in meta['inputs']
            or 'sheet' not in meta['inputs']):
        raise ValueError('Expected the verified frontal reference and an unguided sheet')
    with np.load(path,allow_pickle=False) as data:
        ref = Panel('front',data['front_rgb'],component(data['front_mask'].max(2)>140))
        ref.points = data['front_points']
        if ref.points.shape!=(478,2) or not np.isfinite(ref.points).all():
            raise ValueError('Unusable reference landmarks')
        ref.calibrate(data['front_depth'],data['front_normal'])
    ref.confidence = meta['jawConfidence']
    return ref


def observations(panels):
    images = {}
    for key,o in panels.items():
        contours,_ = cv2.findContours(o.mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
        images[key+'_edges'] = max(contours,key=cv2.contourArea)[:,0]
        if o.points is not None:
            images[key+'_xy'] = o.points
    return images


def initialise(atlas,points,folder,meta,estimate_angles,level_front=False):
    """Use one independent frontal gauge, even if the sheet repeats a front.

    Keep the sheet front as another observation with its own image scale and
    centre. Its landmarks define camera registration, never facial proportions.
    """
    from .fit import initialise as start, evidence
    from . import metrics
    from .frame import infer,leveled,reframe
    from turnaround.cardinal import estimate, QUERIES
    ref = original(folder,meta)
    recipe = meta['recipe']
    span = recipe['pupilSpanMm']
    frames={}
    pupil_roll=sheet_roll=0.
    if level_front:
        frames=dict(reference=infer(ref.points),sheet=infer(points))
        pupil_roll=frames['reference']['rollDeg']
        sheet_roll=frames['sheet']['rollDeg']
        ref.frontal_roll=pupil_roll
    seeds = {}
    if estimate_angles:
        if all(k in atlas and atlas[k].points is not None for k in QUERIES):
            prediction = estimate(observations(atlas))
            for k,row in prediction['estimates'].items():
                if 'wrong direction or repeated front' in row['inspect']:
                    raise ValueError('Ambiguous camera order for '+k)
                az,el,roll = reframe(row['initialDeg'],sheet_roll)
                atlas[k].angles = (-az,el)
                atlas[k].roll_prior = roll
                seeds[k] = {key:v for key,v in row.items() if key!='curve'}
                seeds[k]['rigDeg'] = [az,el,roll]
        for o in atlas.values():
            o.refine_pose = True
    sheet = atlas['front']
    panels = dict(atlas,front=ref)
    body,surface,p = start(panels,leveled(ref.points,pupil_roll),recipe)
    _,center,px = coordinates(leveled(points,sheet_roll),span)
    sheet.cam = Camera(*center,px,0.,0.,sheet_roll)
    # Prevent a duplicate frontal photograph from having twice the outline vote.
    sheet.outlineWeight = ref.outlineWeight = .5
    panels['atlasFront'] = sheet
    metrics.measure({'front':sheet},surface.smooth(body),surface.tri)
    inputs = {k:meta['inputs'][k] for k in ('front','landmarks','recipe')}
    data = dict(inputs={**inputs,**meta['portrait']['inputs']},fit=meta['portrait']['sha256'],
                evidence=evidence({'front':ref}),seeds=seeds,outlineOnly=meta['outlineOnly'],
                review=meta['review'], source='original portrait')
    if frames:
        data['frames']=frames
    return body,surface,p,panels,ref.points,data
