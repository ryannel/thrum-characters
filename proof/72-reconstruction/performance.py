"""Apply Thrum's mesh checks directly to the preview in a private working directory."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile
from time import monotonic
import numpy as np
from prepare import CACHE, HERE, ROOT, roster, sha
from clay.assemble import save
sys.path.insert(0,str(ROOT/'scripts'))
import check_eyes, check_margins, check_bite, check_surface, occlusion
from corner_check import support_problem


def test(name,folder,subset,*,cache=CACHE,here=HERE):
    tests={'eyes':check_eyes.test, 'bite':lambda d:check_bite.check(d,False),
           'margins':check_margins.audit,'skin':check_surface.audit,
           # All transitions are required by the existing corner-support check.
           'occlusion':lambda d:occlusion.test(d,True)}
    report={}
    work=cache/name
    source=work/folder
    info=json.loads((source/'asset.json').read_text())
    digest=sha(source/'face.glb')
    if digest!=info['resources']['lod0.glb'] or not info.get('research') or info['research']['published']:
        raise ValueError('Unverified study')
    with tempfile.TemporaryDirectory(dir=work) as directory:
        root=Path(directory).resolve()
        shutil.copyfile(source/'face.glb',root/'lod0.glb')
        shutil.copyfile(source/'asset.json',root/'asset.json')
        # Use the actual exported dental origin. No published fitting data.
        (root/'fitting').mkdir()
        anchor=(np.asarray(info['oralLight']['originMeters'])-info['eye'])*info['pupilSpanMm']/info['ipd']
        save(root/'fitting/index.json',dict(ipd=info['pupilSpanMm'],anchor=anchor,eyePosition=[0.,0.,0.]))
        for key,fn in tests.items():
            if subset and key not in subset: continue
            start=monotonic()
            result=fn(str(root))
            if result['glb']!=digest:
                raise ValueError('Results from another mesh')
            report[key]=result
            print(name,key,round(monotonic()-start,1),'s',flush=True)
    flags={}
    for key,row in report.items():
        if key=='occlusion':
            issues=[k for k in ('projectedOverlapMm2','tongueOverEnamelMm2') if row[k]]
            issues.extend(k for k in ('cheeks','corners') if row[k].get('failures'))
            if row['corners'] and (issue:=support_problem(row['corners'])):
                issues.append(issue)
        else:
            issues=list(row.get('flags',row.get('intersections',{})))
            if key=='bite' and row['proximal']['intersections']:issues.append('within arch')
            # Keep the actual slit area and height in the results. The margins
            # check treats intersections, not a subpixel slit, as a failure.
        if issues: flags[key]=issues
    record=dict(sha256=digest,flags=flags,checks=report,release=False)
    save(source/('subset.json' if subset else 'performance.json'),record)
    if not subset and (here/name/'actor/face.glb').is_file() and sha(here/name/'actor/face.glb')==digest:
        save(here/name/'performance.json',record)
    print(name,'flags',str(flags)[:450],flush=True)
    return bool(flags)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('names',nargs='+')
    p.add_argument('--only',nargs='+',choices=['eyes','bite','margins','skin','occlusion'])
    p.add_argument('--folder',default='preview')
    args=p.parse_args()
    raise SystemExit(any([test(n,args.folder,args.only) for n in roster(args.names)]))
