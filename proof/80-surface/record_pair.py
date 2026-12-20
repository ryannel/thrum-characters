"""Keep a verified, small record of the exact exports compared in the live viewer."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
BANK=ROOT/'.cache/surface80'


def digest(path):
    from mesh_store import reader
    with reader(path) as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def record(selector, tag, method, label, active):
    item=read(selector)
    web=BANK/item['path']
    cache=web.parent
    source=read(cache/'source.json')
    doc=read(web/'steps.json')
    if not doc['sheet']==item['sheet']==source['sheet']:
        raise ValueError('Different source')
    views=read(web/'views.json')
    if any(v['sheet']!=source['sheet'] for v in views.values()):
        raise ValueError('Mixed references')
    card=read(cache/(tag+'-card.json'))
    checks=read(cache/(tag+'-verified.json'))
    if (checks['key']!=card['key'] or checks['prior']!=doc['steps'][0]['key']
            or checks['lock']['continuous']['intersections']):
        raise ValueError('No verified baseline')
    binary=digest(web/(card['key']+'.bin'))
    if binary[:16]!=card['key']:
        raise ValueError('Mesh changed')
    review={}
    for view,part in [('front','-front'),('left45','')]:
        report=read(cache/(tag+part+'-report.json'))
        if report['export']!=card['key'] or report['view']!=view:
            raise ValueError('Wrong export')
        ray=report['rays']
        review[view]=dict(camera=report['camera'],trusted=report['source'],
                          over45=report['areas']['full']['over45'],
                          gaps=ray['seams']['regions']['pixels'],
                          **{k:ray[k] for k in ('domain','covered','coverage','missed','spill','absentDepth',
                                              'absentNormal','depth','normal','surface','rangeOutliers')})
        review[view]['seams']=ray['seams']
        if 'creases' in ray:review[view]['creases']=ray['creases']
        if 'joins' in ray:
            review[view]['joins']=ray['joins']['abrupt']['pixels']
            if 'crossing' in ray['joins']:review[view]['crossing']=ray['joins']['crossing']
    folder=HERE/'transfer'/source['name']
    folder.mkdir(exist_ok=True,parents=True)
    file=folder/(source.get('variant','hybrid')+'-'+tag+'-run.json')
    entry=dict(id=selector.stem,method=method,source=source,tag=tag,sha256=binary,
               stamp=checks['prior'],frontLock=checks['lock'],review=review)
    if file.exists() and read(file)!=entry:
        raise ValueError('Use a new label to preserve a captured result')
    file.write_text(json.dumps(entry,indent=2)+'\n')
    print(selector.stem,tag,card['key'],method[:12],flush=True)
    if active:
        if doc['steps'][-1]['key']!=card['key']:
            raise ValueError('Selected a different run')
        doc['steps'][-1]['solver']=method
        doc.update(current=label,active=False,updated=datetime.now(timezone.utc).isoformat())
        tmp=web/'record.next'
        tmp.write_text(json.dumps(doc,indent=2)+'\n')
        tmp.replace(web/'steps.json')


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('tag')
    args.add_argument('slots',nargs='+')
    args.add_argument('--live',action='store_true')
    args.add_argument('--label',default='Two views merged')
    args.add_argument('--manifest',type=Path,default=HERE/'transfer/freeze.json')
    a=args.parse_args()
    manifest=read(a.manifest)
    if manifest['tag']!=a.tag or not manifest['files']:
        raise ValueError('Missing method')
    changes=[path for path,h in manifest['files'].items() if digest(ROOT/path)!=h]
    if changes:raise ValueError('Settings changed since freeze '+str(changes))
    for slot in a.slots:
        record(BANK/'subjects'/(slot+'.json'),a.tag,digest(a.manifest),a.label,a.live)

