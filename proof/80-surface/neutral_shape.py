"""Neutral sculpt experiments. Inputs and cameras are shared by all candidates."""
from pathlib import Path
from datetime import datetime,timezone
from time import monotonic
import numpy as np
from run_pair import CACHE,read,save,inputs
from shape_check import plates,note,from_viewer
from third import ORDER,lens
from checkpoint import export
from publish_step import WEB
from swept import contacts
from base import unit,ramp
from depth.shell.surface import normals,average,topology
from clay.sculpt import freedom,safe,reconstruct
from clay.verify import Rig


def seed(s,tag):
    folder=CACHE/tag/'sculpt'
    card=read(folder/'card.json')
    v,t=from_viewer(s,card)
    if 'bodyCount' in card:
        return v,t,card['bodyCount']
    # Pilot scaffold, read from storage exactly as inspected.
    rig=Rig(folder/'clay.glb')
    return v,t,len(v)-len(rig.parts['Eyes'][0])


def write(s,dest,images,v,t,split,log,*,label='One surface',exterior=False,calibration=None):
    dest.mkdir(parents=True,exist_ok=True)
    f=images[0].camera
    n=normals(v,t)
    code=np.uint8(np.clip(np.rint(n@f.R.T*[-127.5,127.5,127.5]+127.5),0,255))
    card=export((f.project(v),t,code))
    card.update(title=label,description='One neutral surface. All shading uses the exported triangles.',
                stage=len(images),sheet=s.raw['inputs']['sheet'],used=[e.name for e in images],
                cameras={e.name:e.camera.record() for e in images},bodyCount=split,joined=True,
                trianglesOnly=True,exteriorOnly=exterior)
    if log and log[-1].get("step")=="base":
        card["baseDisk"]=log[-1]["disk"]
    if calibration:
        data=read(CACHE/(calibration+'-calibration.json'))
        if data['cameras']!=card['cameras']:
            raise ValueError('Saved cameras do not match measurement calibration')
        card['range']=data.get('range',{})
        card['calibration']=calibration
    copy,tri=from_viewer(s,card)
    drift=float(np.abs(copy-v).max())
    if not np.array_equal(tri,t) or drift>1.e-5*s.fixture.span:
        raise ValueError('Geometry changed during export')
    solids=t[t.max(1)<split]
    crossing=int(contacts([copy],solids,[[0,0]])[0].sum())
    if crossing:
        raise ValueError('Export intersects on '+str(crossing)+' triangles')
    save(dest/'solve.json',dict(steps=log,driftMm=drift,skinContacts=crossing,
         topology=topology(copy[:split],solids)))
    save(dest/'card.json',card)
    print('Snapshot',card['key'],len(v),len(t),'drift',drift,flush=True)
    return card


def display(s,card):
    display_steps(s,[card])


def display_steps(s,cards):
    doc=read(WEB/'steps.json')
    if not cards or any(card['sheet']!=doc['sheet'] for card in cards) or doc['sheet']!=s.raw['inputs']['sheet']:
        raise ValueError('Mixed capture')
    path=WEB/'work-steps.json'
    if any(c['cameras']!=cards[0]['cameras'] or c.get('range')!=cards[0].get('range') for c in cards):
        raise ValueError('Different camera frames')
    if len(cards)>1 and any(a['stage']>=b['stage'] or a['used']!=b['used'][:a['stage']]
                            for a,b in zip(cards,cards[1:])):
        raise ValueError('Steps must add observations in order')
    doc.update(steps=list(cards),current='Neutral sculpt · In review',active=False,
               updated=datetime.now(timezone.utc).isoformat())
    temp=path.with_suffix('.tmp')
    import json
    temp.write_text(json.dumps(doc,separators=(',',':'),allow_nan=False))
    temp.replace(path)


def try_fit(s,tag,settings,*,start='human1',cal='optic1',preview=False):
    v,t,count=seed(s,start)
    images=plates(s,cal)
    span=s.fixture.span
    if any(op=='recess' for op,_ in settings):
        from shape_check import with_tone
        images=with_tone(s,images)
    exterior=bool(read(CACHE/start/'sculpt'/'card.json').get('exteriorOnly',False))
    v,t,count,log,exterior=reconstruct(v,t,count,images,span,settings,exterior=exterior,debug=True)
    dest=CACHE/tag/'sculpt'
    card=write(s,dest,images,v,t,count,log,exterior=exterior,calibration=cal)
    if preview:
        display(s,card)
    note(s,images,card,dest/'search.json')
    return card
