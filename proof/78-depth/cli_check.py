"""Verify the standalone portrait command and optional high-resolution source."""
import json
from pathlib import Path
import struct
import sys
from common import HERE, ROOT, CACHE, read, sha, np
from experiment import SOURCES, dest
from data import new_source,paths
from turnaround import inputs


def packed(name):
    src = ROOT/'sources'/name
    folder = CACHE/name/'close-up'
    atlas,fields,ref,row = new_source(name)
    result = inputs.pack(src/'front.png',read(src/'recipe.json'),atlas,fields,folder,row['review'],
                         reference=ref,legacy=row['previous'],portrait_fields=src)
    expected = paths(name,'alternative')[0]
    assert result==read(expected/'source.json')
    assert sha(folder/'source.json')==sha(expected/'source.json')
    for k in ('fit','test','portrait'):
        assert sha(folder/(k+'.npz'))==sha(expected/(k+'.npz'))
    print(name,'portrait measurements and pack verified',sha(folder/'source.json'),flush=True)


def compare_export(path,reference):
    """Geometry, weights, animation, metadata and padding remain exact.

    Recomputing normals after insert translation can leave machine-epsilon
    components along an analytic zero. Restrict any discrepancy to the
    documented eye normal accessor and report it, including both digests.
    """
    a,b = path.read_bytes(),reference.read_bytes()
    if a==b:
        return 'identical GLB'
    assert len(a)==len(b) and a[:4]==b'glTF'
    n = struct.unpack_from('<I',a,12)[0]
    doc = json.loads(a[20:20+n])
    eyes, = [m for m in doc['meshes'] if m['name']=='Eyes']
    prim, = eyes['primitives']
    j = prim['attributes']['NORMAL']
    access = doc['accessors'][j]
    assert access['componentType']==5126 and access['type']=='VEC3' and 'sparse' not in access
    view = doc['bufferViews'][access['bufferView']]
    assert view.get('byteStride',12)==12 and view['buffer']==0
    start = n+28+view.get('byteOffset',0)+access.get('byteOffset',0)
    stop = start+access['count']*12
    assert a[:start]==b[:start] and a[stop:]==b[stop:]
    x,y = [np.frombuffer(u[start:stop],'<f').reshape(-1,3) for u in (a,b)]
    delta = abs(x-y)
    for arr in x,y:
        assert np.isfinite(arr).all() and abs(np.linalg.norm(arr,axis=1)-1.).max()<2*np.finfo('f').eps
    assert max(np.abs(arr[delta!=0]).max() for arr in (x,y))<32*np.finfo(float).eps
    print('Reference',sha(reference),'eyes NORMAL only',np.count_nonzero(delta),'components',
          'max delta',delta.max(),flush=True)
    return 'identical geometry and rig'


def check(name,log,method):
    seen = 0
    for line in (HERE/'checks'/log).read_text().splitlines():
        if line.startswith(('Private candidate ','Checked candidate ')):
            path,digest = line.split(' SHA256 ')
            path = ROOT/path.split(' candidate ',1)[1]
            label = method+('-checked' if line.startswith('Checked') else '')
            score = read(path.with_name('score.json'))
            study = read(HERE/name/'scores'/('direct' if method=='direct' else method)/(label+'.json'))
            assert sha(path)==digest and study['glb']==sha(dest(name,label))
            matching = compare_export(path,dest(name,label))
            assert score['glb']==digest and not score['published']
            # The stock recipe uses a new display name. Compare equipment
            # and numerical outputs, independent of JSON display metadata.
            assert score['acceptance']==study['acceptance'] and score['views'].keys()==study['views'].keys()
            for key,view in score['views'].items():
                assert all(study['views'][key][k]==v for k,v in view.items())
            seen += 1
            print(name,method,label,digest,matching,'and scores',len(score['views']),flush=True)
    assert seen==2


def coupled():
    """Audit the unlisted coupled run against a sealed input and separate GLB."""
    from band_views import records
    from depth import evaluate
    from render import Source
    from turnaround.fields import measurement
    check('orla','coupled.txt','direct')
    expected,score,checked,_ = records('orla','direct','balanced')
    path, = [Path(s.split(' candidate ')[1].split(' SHA256 ')[0])
             for s in (HERE/'checks/coupled.txt').read_text().splitlines()
             if s.startswith('Coupled candidate ')]
    note = read(path.with_name('report.json'))
    assert note['parent']==sha(path.parent.parent/'checked/clay.glb')
    assert note['after']['clear'] and note['published'] is False
    assert note['used']==checked['used']
    assert score['views']==read(path.with_name('score.json'))['views']
    print(sha(path),compare_export(path,expected),'and scores',len(score['views']))
    base = path.parent/'evidence'
    export = read(base/'index.json')
    assert tuple(score['views'])==tuple(export['views'])
    assert export['glb']==sha(path) and export['published'] is False
    s = Source('orla','direct')
    geo = s.fixture.geometry(path)[0]
    for k,item in export['views'].items():
        for r in item.values():
            assert sha(base/r['file'])==r['sha256']
        view = measurement(s.native,k,s.raw)
        hit,_,z = view.render(*geo)
        with np.load(base/item['numeric']['file'],allow_pickle=False) as rec:
            np.testing.assert_array_equal(rec['renderedMm'],np.where(hit>=0,z,np.nan))
            np.testing.assert_array_equal(rec['sourceMm'],np.where(view.valid,view.z,np.nan))
            np.testing.assert_array_equal(rec['domain'],s.domain(k)[0])
            np.testing.assert_array_equal(rec['signedMm'],rec['renderedMm']-rec['sourceMm'])
            for b,a in zip(('depth','local','fine'),('signedMm','localMm','fineMm'),strict=True):
                stats = score['views'][k][b]
                assert evaluate.summarize(rec[a],view.valid,stats['tolerance'])==stats
        print(k,'coupled GLB, source, mask and three native tests verified')


def evidence():
    """The unlisted stock-recipe replay must retain every diagnostic sample."""
    from compare import score_file
    check('orla','evidence.txt','direct')
    expected = read(score_file('orla','direct','direct-checked'))
    path, = [Path(s.split(' candidate ')[1].split(' SHA256 ')[0])
             for s in (HERE/'checks/evidence.txt').read_text().splitlines()
             if s.startswith('Checked candidate ')]
    base = path.parent/'evidence'
    report = read(base/'index.json')
    assert report['glb']==sha(path) and not report['published']
    assert report['views'].keys()==expected['views'].keys()
    for k,item in report['views'].items():
        old = expected['views'][k]['archive']
        for r in item.values():
            assert sha(base/r['file'])==r['sha256']
        with (np.load(base/item['numeric']['file'],allow_pickle=False) as rec,
              np.load(HERE/old['file'],allow_pickle=False) as ref):
            assert set(rec.files)==set(ref.files)|{'domain'}
            assert rec['domain'].sum()==expected['views'][k]['allInterior']['depth']['n']
            for field in ref.files:
                np.testing.assert_array_equal(rec[field],ref[field])
            print(k,'identical source, native render, three bands and camera',rec['domain'].shape)


if __name__=='__main__':
    check('orla','unlisted.txt','direct')
    if '--packed' in sys.argv:
        for subject in SOURCES:
            packed(subject)
    if '--full' in sys.argv:
        check('arun','high-resolution.txt','alternative')
    if '--evidence' in sys.argv:
        evidence()
    if '--balance' in sys.argv:
        coupled()
