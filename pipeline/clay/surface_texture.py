"""Bake only the reviewed, registered clean plates onto the moving HM08 head."""
import json
import shutil
from time import monotonic

import numpy as np
from PIL import Image

from banana import sha
from depth.camera import Camera
from . import assemble
from .observations import all_views, checked, DENSE
from .texture import exposure, bake_surface, prepare_panel


def read(path):
    return json.loads(path.read_text())


def verify_capture(source, atlas, fields, inputs):
    """The review and both fields must name the same clean colour sheet."""
    plate = atlas / 'sheet.jpg'
    review = atlas / 'review.json'
    dig = sha(review)
    info = read(review)
    skin = read(atlas / 'skin-review.json')
    parent = source / 'front.png'
    if inputs['conditioning'] != inputs['front']:
        parent = atlas / 'illumination.png'
        if checked(parent, source/'front.png') != inputs['conditioning']:
            raise ValueError('Different lighting correction parent')
    if (sha(source/'front.png') != inputs['front']
            or checked(plate, parent) != inputs['sheet']
            or info['sha256'] != inputs['sheet']
            or skin['sheet'] != inputs['sheet'] or skin['review'] != dig
            or skin['blockers'] or len(info['cells']) != len(DENSE)
            or any(row['light']['flags'] for row in info['cells'])):
        raise ValueError('Expected one approved clean turnaround from this person')
    for key in ('normal', 'depth'):
        path = fields/(key+'.png')
        if checked(path, plate) != inputs[key] or read(path.with_suffix('.json'))['approvedReview'] != dig:
            raise ValueError('Field or review does not belong to this sheet')
    return plate, info


def calibrated_plates(source,atlas,fields,panels,report,native,parts,origin,span):
    plate,info = verify_capture(source,atlas,fields,report['inputs'])
    with Image.open(plate) as image, Image.open(fields/'normal.png') as field:
        if image.size != field.size or list(image.size) != info['size']:
            raise ValueError('Different map sizes')
        for key,row in zip(DENSE,info['cells'],strict=True):
            obs = panels[key]
            calibration = native['views'][key]
            tile = image.crop(row['crop'])
            if list(tile.size) != calibration['size']:
                raise ValueError('Camera grid differs from the original capture')
            obs.cam = Camera(**report['cameras'][key]).resample(.25)
            obs.metric = True
            if key in ('above','below'):
                obs.pole = key
            prepare_panel(obs,np.array(tile.convert('RGB')),parts,origin,None,span,None,
                          np.asarray(field.crop(row['crop']).convert('RGB')),calibration['normalSigns'])


def register_material(panels, parts, origin, span):
    """Match plate detail against the actual moving rest cage. Record low confidence."""
    from base import unit
    from depth.shell.match import raster_normals, features
    points,normal,tri=[],[],[]
    count=0
    for part in parts:
        pos,_,n,_,_,f,_=part.frame()
        points.append((pos-origin)*100.)
        normal.append(n)
        tri.append(f.astype(np.int32)+count)
        count+=len(pos)
    v,n,t=np.vstack(points),np.vstack(normal),np.vstack(tri)
    report={}
    for key,o in panels.items():
        if o.normal is None:
            raise ValueError('Missing registered normal field '+key)
        actual,seen,_=raster_normals(o.cam,(o.w,o.h),v,t,n)
        normal=unit(o.normal*o.signs)
        valid=o.mask & (np.linalg.norm(o.normal,axis=2)>.35)
        flow,trust,info=features(actual,seen,normal,valid,o.cam.scale*span)
        o.material_lookup=np.dstack((flow,trust)).astype('f')
        report[key]=info
        print('Match',key,round(info['support'],3),info['folded'],flush=True)
    return report


def bake(source,work,sculpt,folder,atlas,fields,native_folder,size=3072,*,align=True):
    start=monotonic()
    assembly=read(work/'assembly.json')
    report=read(sculpt/'report.json')
    native=read(native_folder/'registration.json')
    panels,_,meta=all_views(folder)
    if (meta.get('outlineOnly') or 'guide' in meta['inputs']
            or meta.get('identityFrom')!='sheet front'
            or report.get('reference',{}).get('outlineOnly')
            or report['inputs']!=dict(meta['inputs'],recipe=sha(source/'recipe.json'))
            or report['inputs']!=assembly['inputs'] or native['inputs']!=meta['inputs']
            or report['calibration']!=native['calibration']
            or assembly['sculpt']!=report['sha256'] or report['sha256']!=sha(sculpt/'clay.glb')
            or assembly['cage']!=report['cage'] or report['cage']!=sha(sculpt/'cage.npz')
            or report['fit']!=meta['fit'] or report.get('additionalFit')!=meta['test']
            or set(report['cameras'])!=set(panels)):
        raise ValueError('Unapproved colour, mismatched rig, split or capture')
    parts=[m for m in assemble.load_meshes(work,assembly) if m.name in ('Face','Neck')]
    if [m.name for m in parts]!=['Face','Neck']:
        raise ValueError('Missing skin parts')
    origin=np.asarray(assembly['origin'])
    span=report['spanMm']
    d=work/'sources'/source.name
    calibrated_plates(source,atlas,fields,panels,report,native,parts,origin,span)
    colour=dict(mode='Single clean turnaround',hashes=meta['inputs'],lightingValidated=True,
                registration=sha(native_folder/'registration.json'),fit=sha(sculpt/'report.json'),
                approval=sha(atlas/'skin-review.json'))
    if align:
        colour['sampling']=register_material(panels,parts,origin,span)
    colour['hairFree']=True
    gains=exposure(panels,parts[0],origin,span)
    maps=d/'maps'
    checks={}
    for part in parts:
        checks[part.name]=bake_surface(part,panels,origin,span,gains,maps,
                                      size if part.name=='Face' else min(size,1536),
                                      portrait=None)
        print(part.name,checks[part.name],round(monotonic()-start,1),'s',flush=True)
    shutil.copyfile(maps/'base.jpg',maps/'skin.jpg')
    names=['skin.jpg']+[p+f for p in ('','neck-') for f in ('base.jpg','normal.jpg','orm.png')]
    assemble.save(work/'material.json',dict(assembly=sha(work/'assembly.json'),inputs=report['inputs'],
                  colour=colour,exposure=gains,statistics=checks,textures={k:sha(maps/k) for k in names},
                  seconds=monotonic()-start))
