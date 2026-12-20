"""Replay the two-view merge from registered inputs. Private viewer only."""
from pathlib import Path
import argparse
import sys
sys.path.insert(1,str(Path(__file__).resolve().parents[1]/'78-depth'))

from stereo import build, tracks, FIT, unpack
from front import inputs, read, save, OUT, CACHE, np
from scan import load, directory
from oblique import prepare_cell
from publish_step import WEB, update
from stamp import run as stamp
from merge_audit import audit
from raster import raster, sample


def publish(s,report,active=False):
    key='left45'
    views=read(WEB/'views.json')
    a,b,c,_=tracks(s,key)
    if c.record()!=report['camera'] or report['input']!=s.raw['views'][key]['pack']:
        raise ValueError('Camera or source changed since the merge')
    if not np.allclose(views['front']['offset'],s.camera('front').offset):
        raise ValueError('Viewer is showing a different reference')
    ids=np.ravel(list(FIT.values()))
    steps=[report['prior'],report['merged']]
    views[key].update(c.record())
    for card in steps:
        q,t,_=unpack(card)
        d=raster(q,t,*s.shape('front'))[2]
        world=s.camera('front').unproject(np.c_[a[ids],sample(d,a[ids])])
        for name,expected,projected in [('front',a[ids],a[ids]),(key,b[ids],c.project(world)[:,:2])]:
            views[name].setdefault('marks',{})[card['key']]=dict(expected=expected,projected=projected)
    save(WEB/'next-views.json',views)
    (WEB/'next-views.json').replace(WEB/'views.json')
    doc=read(WEB/'steps.json')
    doc['steps']=steps
    save(WEB/'next.json',doc)
    (WEB/'next.json').replace(WEB/'steps.json')
    update('','',current='Front map preserved · Left ¾ still has differences',active=active)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--live',action='store_true',help='Update the existing private comparison')
    args=parser.parse_args()
    s=inputs(args.name)
    for key in ('front','left45'):
        if not (directory(s)/(key+'.npz')).exists():
            load(s,key,build=True)
    stamp(s,continuous=True)
    prepare_cell(s,'left45')
    build(s,'left45')
    report=read(OUT/'stereo.json')
    audit(s,report['merged'],'stereo-audit')
    if args.live:
        publish(s,report)


if __name__=='__main__':
    main()
