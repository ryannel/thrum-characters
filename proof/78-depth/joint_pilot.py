"""Compare ordinary joint descent against the initial Orla and transfer prototypes."""
from common import np,HERE,ROOT,CACHE,read,sha,save
from depth.rays import digest
from clay.verify import Rig
from hashlib import sha256
import json,sys


def content(a):
    return sha256(json.dumps(a,allow_nan=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def snapshot():
    controls={}
    for mode,prefix in [('continuation',CACHE),('mutual',CACHE/'mutual-control')]:
        folder=HERE/'control'/mode
        for key in ('head','hm','body'):
            record=read(folder/(key+'.json'))
            if key=='body':
                for group,v in record['fits'].items():
                    code=sha(prefix/('continuation-body-'+group+'.glb'))
                    assert v['export']==code
                    controls[mode+'/'+key+'/'+group]=dict(glb=code,measure=content(v['rays']))
            else:
                file=prefix/('continuation-'+('ellipsoid' if key=='head' else key)+'.glb')
                assert record['glb']==sha(file)
                controls[mode+'/'+key]=dict(glb=record['glb'],measure=content(record['exported']))
    examples={}
    tasks=[('orla','saved','continuation')]+[(n,k,'mutual') for n in ('orla','arun') for k in ('saved','direct')]
    for person,kind,mode in tasks:
        folder=HERE/person/mode
        path=CACHE/person/mode/kind/'clay.glb'
        data=read(folder/(kind+'.json'))
        scores=read(folder/(kind+'-scores.json'))
        assert data['glb']==scores['glb']==sha(path)
        v,t=Rig(path).parts['Skin']
        old=data['checked']['steps'][0]
        examples['/'.join((person,kind,mode))]=dict(glb=sha(path),skin=digest(v),triangles=digest(t),parent=data['parent'],
            calibrated=scores['calibration'],native=scores['evidence'],scores=content(scores['views']),
            sections=data['section'],coverage=data['coverage'],directions=content(old['steps']),
            checks=data['checked']['safety'],proposal=old['output'])
    return dict(controls=controls,results=examples)


if __name__=='__main__':
    dest=HERE/'joint-pilot.json'
    result=snapshot()
    if '--record' in sys.argv and not dest.exists():
        save(dest,dict(control=read(HERE/'control/mutual/hm.json')['design'],
                       study=read(HERE/'orla/mutual/saved.json')['design'],**result))
    before=read(dest)
    for k in ('controls','results'):
        assert before[k].keys()==result[k].keys()
        for p,row in result[k].items():
            for field,value in row.items():
                assert value==before[k][p][field],(p,field,content(value),content(before[k][p][field]))
            print(p,'verified',row['glb'])
    print('All geometry, visibility changes and native measurements reproduce',sha(dest))
