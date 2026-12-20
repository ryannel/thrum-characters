"""Read the sparse native depth witnesses and independently rebuild the classes."""
import sys
import cv2
from common import HERE,CACHE,ROOT,read,sha,np
from cells import meta,storage,QUERIES,GROUPS
from depth.rays import digest
from render import Source


def classified(s,k,groups=('main','ring','all')):
    report=read(HERE/s.name/(s.target+'-cells.json'))
    assert report['program']==sha(HERE/'cells.py') and report['code']==meta()['code']
    assert report['source']==sha(s.native/'registration.json') and report['cameras']==sha(s.cal/'cameras.json')
    r=report['views'][k]
    file=storage(s.name,s.target,k)
    assert sha(file)==r['archive']
    dom,valid,z=s.domain(r['key'])
    assert digest(dom)==r['domain'] and digest(valid)==r['mask']
    select=valid[dom]
    total=len(select)
    maps={}
    strict=None
    with np.load(file,allow_pickle=False) as rec:
        for mode,group in QUERIES:
            label=mode+'-'+group
            if group=='all':
                seen=strict.copy() if mode=='free' else np.zeros(total,bool)
            use=select if mode=='bounded' else np.ones(total,bool)
            probe=use&~seen
            saved=rec[label]
            state=np.full(total,-2,np.int8)
            state[seen]=1
            state[probe]=np.where(np.isnan(saved),-1,np.isfinite(saved))
            actual=r['measures'][label]
            assert digest(state)==actual['digest'] and len(saved)==actual['probe']
            if mode=='bounded':
                good=np.isfinite(saved)
                assert np.all(abs(z[dom][probe][good].astype(float)-saved[good])<=report['tolerance']+1.e-10)
            seen=state==1
            if mode=='sampling' and group=='all':
                strict=seen
            if group in groups:
                maps[label]=state
    return dom,valid,maps


def classification(dom,valid,maps,group):
    out=np.zeros(dom.shape,'uint8')
    f=maps['free-'+group]
    c=maps['bounded-'+group]
    q=np.full(len(f),4,np.uint8)
    q[f==0]=3
    q[(f==1)&(c==0)]=2
    q[c==1]=1
    q[~valid[dom]]=5
    out[dom]=q
    return out


def check(log,n,kind,group):
    from turnaround.ray_check import COLOURS
    lines=(HERE/'checks'/log).read_text().splitlines()
    path,=[ROOT/q.removeprefix('Private ray check ') for q in lines if q.startswith('Private ray check ')]
    doc=read(path)
    ref=read(HERE/n/(kind+'-cells.json'))
    s=Source(n,kind)
    assert doc['toleranceMm']==ref['tolerance']
    assert not list(path.parent.rglob('*.glb'))
    assert sha(path.parent/'preview.jpg')==doc['preview']
    assert doc['published'] is False
    groupkeys=[s.front if key=='front' else key for key in GROUPS[group]]
    assert doc['witnesses']==groupkeys
    assert len(doc['views'])==len(ref['views'])
    total=0
    for k,row in ref['views'].items():
        key=row['key']
        v=doc['views'][key]
        assert v['witnesses']==[j for j in groupkeys if j!=key]
        spec=s.raw['views'][key]
        assert all(v[tag]==spec[j] for tag,j in [('camera','camera'),('silhouette','source'),
                    ('valid','mask'),('depth','reference')])
        def match(c,d):
            assert c['valid']==d['valid'] and c['possible']==d['boundedWitness']
            assert c['rangeConflict']==d['rangeOnly'] and c['outlineConflict']==d['silhouetteAlone']
            assert c['boundedRejected']==d['boundedRejected'] and c['undecided']==d['boundedUnknown']==0
        match(v['counts'],row['groups'][group])
        for label,r in row['regions'].items():
            match(v['regions'][label],r[group])
        dom,valid,maps=classified(s,k,(group,))
        assert sha(path.parent/v['arrays']['file'])==v['arrays']['sha256']
        with np.load(path.parent/v['arrays']['file'],allow_pickle=False) as a:
            assert np.array_equal(a['valid'],valid) and np.array_equal(a['domain'],dom)
            for tag in ('free','bounded'):
                assert np.array_equal(a[tag][dom],maps[tag+'-'+group])
                assert np.array_equal(a[tag]==1,np.isfinite(a[tag+'Mm']))
            label=classification(dom,valid,maps,group)
            assert np.array_equal(label,a['labels'])
        picture=path.parent/v['map']['file']
        assert sha(picture)==v['map']['sha256']
        assert np.array_equal(cv2.imread(str(picture))[:,:,::-1],COLOURS[label])
        total+=int(dom.sum())
        print(n,kind,group,key,row['interior'],'interior states, native PNG and regions identical',flush=True)
    print(total,'interior rays matched. No GLB in the check folder.',flush=True)


if __name__=='__main__':
    for item in sys.argv[1:]:
        check(*item.split('/'))
