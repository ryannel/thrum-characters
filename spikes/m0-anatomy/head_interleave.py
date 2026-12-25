"""Half-frame stress check. Never blend across independent takes."""
import argparse
import hashlib
import bpy
import numpy as np
from trial import ACTORS
from study import CANDIDATES,CLOCK,RIGID,dump,aggregate,reports
from playback import Playback
from head_audit import crossings
from head_build import vertices


def check(name,actor):
    p=Playback(name,actor)
    path=p.folder/'trial.blend'
    with path.open('rb') as src:sha=hashlib.file_digest(src,'sha256').hexdigest()
    bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=False,use_scripts=False)
    scene=bpy.context.scene
    dg=bpy.context.evaluated_depsgraph_get()
    arm=scene.objects['Deform']
    parts={k:scene.objects[k] for k in p.parts}
    stats=[]
    cuts=[]
    for take,(a,b) in enumerate(CLOCK,1):
        for f in range(a,b):
            scene.frame_set(f,subframe=.5)
            dg.update()
            q={k:vertices(obj,dg)*1000 for k,obj in parts.items()}
            rigid={}
            for part in RIGID:
                if part.startswith('Upper'):continue
                key={'EyeLeft':'Gaze.L','EyeRight':'Gaze.R'}.get(part,'Jaw')
                link=arm.pose.bones[key]
                rigid[part]=np.asarray((link.matrix@link.bone.matrix_local.inverted()).to_3x3())
            for row in reports(p.parts,p.groups,q,'blender-interpolated',rigid):
                stats.append(dict(frame=f+.5,**row))
            hits,_=crossings(q,p.parts)
            if hits:
                cuts.append(dict(frame=f+.5,counts={k:len(v) for k,v in hits.items()},
                                pairs={k:v.tolist() for k,v in hits.items()}))
        print(p.folder.name,take,'failures',sum(not r['passed'] for r in stats),'cut frames',len(cuts),flush=True)
    bytag={k:aggregate([r for r in stats if r['region']==k]) for k in sorted({s['region'] for s in stats})}
    result=dict(blend_sha256=sha,poses=sum(b-a for a,b in CLOCK),all=aggregate(stats),
                by_region=bytag,crossings=cuts,failures=[r for r in stats if not r['passed']])
    dump(p.folder/'interleaved.json',result)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    return not cuts and result['all']['passed']


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('candidate',choices=CANDIDATES)
    args.add_argument('actor',choices=ACTORS)
    a=args.parse_args()
    if not check(a.candidate,a.actor):raise SystemExit(1)

