"""Paired, original-denominator and silhouette tests on the ablated GLB."""
from common import HERE,read,sha,np,save
from confidence_fit import location,manifest
from cells_export import test_points,counts
from cells_readback import classified,classification
from cells import measurement,Cells,plate,Image,component,digest,interior,MARGIN
from render import Source
from compare import check_export
from clay import score
import profiles
import sys


def run(n,kind):
    s=Source(n,kind)
    original=read(HERE/n/(kind+'-cells.json'))
    earlier=read(HERE/n/(kind+'-joint.json'))
    baseline='ten-checked' if kind=='saved' else 'direct-checked'
    path=location(n,kind).with_name('checked')/'clay.glb'
    record=read(manifest(n,kind))
    assert record['code']==sha(HERE/'confidence_fit.py') and record['protocol']==sha(HERE/'confidence-protocol.md')
    assert record['parent']==sha(check_export(n,baseline)) and record['checked']['sha256']==sha(path)
    assert record['sweep']['passed'] and record['sweep']['glb']==sha(path)
    limits=read(HERE/'tolerances.json')['limits']
    tol=original['tolerance']
    results=dict(program=sha(HERE/'confidence_eval.py'),fit=sha(manifest(n,kind)),glb=sha(path),
       baseline=record['parent'],protocol=record['protocol'],views={},changes={},joint={},published=False)
    targets={}
    assert sha(plate(s.atlas))==s.reg['inputs']['sheet']
    with Image.open(plate(s.atlas)) as img:
        for k,r in zip(s.ring,read(s.atlas/'review.json')['cells'],strict=True):
            mask=component(np.asarray(img.crop(r['crop']).convert('RGB')).min(2)<220)
            assert digest(interior(mask))==s.raw['views'][k]['source']
            targets[k]=Cells.from_mask(s.camera(k),mask,pixels=MARGIN,margin=tol)
    geom=s.fixture.geometry(path)
    for k,item in original['views'].items():
        key=item['key']
        view=measurement(s.native,key,s.raw,normals=True)
        dom,valid,maps=classified(s,k,('all',))
        codes=classification(dom,valid,maps,'all')
        rois=score.windows(view,s.fixture,dom)
        result,fields,h,z=score.measure(view,geom,dom,rois,limits,s.fixture.span)
        result['renderedDigest']=digest(np.where(h>=0,z,np.nan))
        results['views'][key]=result
        previous=s.report(baseline,key)
        actual=s.values(key,baseline,'renderedMm')
        assert digest(actual)==previous['renderedDigest']
        before=np.isfinite(actual)
        after=h>=0
        change=dict(lost=int((valid&before&~after).sum()),gained=int((valid&~before&after).sum()))
        assert change['gained']-change['lost']==previous['depth']['missing']-result['depth']['missing']
        for field in ('depth','local','fine'):
            assert previous[field]['valid']==result[field]['valid']
            change[field]=result[field]['within']-previous[field]['within']
        results['changes'][key]=change
        ok=abs(fields['depth'])<=tol
        both=test_points(view,z,ok,[t for j,t in targets.items() if j!=key])
        c=counts(valid,codes,after,ok,both,result['depth'])
        groups=results['joint'][k]=dict(groups=c,regions={},digest=digest(both))
        for label,region in rois.items():
            if region is None:
                continue
            _,box,m=region
            groups['regions'][label]=counts(valid[box]&m,codes[box],after[box],ok[box],
                      both[box],result['regions'][label]['depth'])
        old=earlier['views'][k][baseline]['groups']
        change['joint']=(c['possible']['joint']-old['possible']['joint'])/int(valid.sum())
        print(n,kind,k,'lost',change['lost'],'gained',change['gained'],'change pp',
             np.round([100*change[t] for t in ('depth','local','fine','joint')],4),flush=True)
        del fields,h,z,actual,both,maps
    results['acceptance']=score.certify(results['views'])
    assert not results['acceptance']['complete']
    results['outline']=profiles.compare(s,{'rejected':path})
    if kind=='direct':
        saved=Source(n,'saved')
        domain=saved.domain('front')[0]
        front=measurement(saved.native,'front',saved.raw,normals=True)
        r=score.windows(front,saved.fixture,domain)
        result,_,h,z=score.measure(front,saved.fixture.geometry(path),domain,r,limits,saved.fixture.span)
        result['renderedDigest']=digest(np.where(h>=0,z,np.nan))
        results['unusedPortrait']=result
        prev=saved.report(baseline,'front')['depth']['within']
        print('Unused portrait before and after',prev,result['depth']['within'],flush=True)
    save(HERE/n/'conflicts'/(kind+'-scores.json'),results)


if __name__=='__main__':
    for arg in sys.argv[1:]:
        run(*arg.split('/'))
