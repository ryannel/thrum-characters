"""Account for each missing sample with a full-GLB first hit, without changing its score."""
from common import HERE,ROOT,read,sha,save,np
from clay import score
from clay.verify import Rig
from data import paths
from fields import native
from turnaround.fields import measurement
from depth.rays import digest
from depth.evaluate import summarize
from compare import check_export
from report import scores,table,num,pct,order,title,csv_file
from experiment import SOURCES,verify


def why(name,target):
    method = 'ten-checked' if target=='saved' else 'direct-checked'
    source = scores(name,target,method)
    path = check_export(name,method)
    rig = Rig(path)
    cal = paths(name,target)[-1]
    fixture = score.Fixture.load(cal,read(cal/'cameras.json'))
    _,whole = fixture.geometry(path)
    part = np.concatenate([np.full(len(t),i,'i') for i,(_,t) in enumerate(rig.parts.values())])
    doc = dict(calibration=sha(cal/'cameras.json'),asset=sha(path),views={})
    for key in order(target):
        source_data = source[key]
        archive = HERE/source_data['archive']['file']
        assert sha(archive)==source_data['archive']['sha256']
        with np.load(archive,allow_pickle=False) as rec:
            cut = rec['renderedMm']
        assert digest(cut)==source_data['renderedDigest']
        view = measurement(native(name,target),key)
        hit,_,z = view.render(*whole)
        visible = hit>=0
        lost = view.valid&~np.isfinite(cut)
        assert not np.any(~visible&np.isfinite(cut)&view.valid)
        ok = view.valid&visible
        difference = np.where(visible,z-view.z,np.nan)
        limit = source_data['depth']['tolerance']
        assert summarize(difference,view.valid,limit)==source_data['fullExport']
        changed = view.valid&np.isfinite(cut)&(np.abs(z-cut)>.001)
        pieces = {}
        for i,k in enumerate(rig.parts):
            assigned = ok&(part[hit]==i)
            restored = lost&assigned
            pieces[k] = dict(cutMiss=int(restored.sum()),within=int((restored&(abs(difference)<=limit)).sum()),
                             changedHit=int((assigned&changed).sum()))
        result = dict(valid=int(view.valid.sum()),absent=int((lost&~visible).sum()),
            missing=int(lost.sum()),changed=int(changed.sum()),parts=pieces)
        assert result['missing']==source_data['depth']['missing']
        assert result['absent']==source_data['fullExport']['missing']
        assert result['missing']==sum(r['cutMiss'] for r in pieces.values())+result['absent']
        assert result['changed']==sum(r['changedHit'] for r in pieces.values())
        assert result['changed']+result['missing']-result['absent']==source_data['uncroppedChange']
        doc['views'][key] = result
        print(name,target,key,'missing',result['missing'],'absent',result['absent'],
              'restored',[(k,v['cutMiss']) for k,v in pieces.items() if v['cutMiss']],flush=True)
    save(HERE/name/(target+'-misses.json'),doc)
    return doc


def generate():
    lines = ['# Missing measurements and visibility','',
        '[Study](README.md) · [Full accounting](missing.csv) · [Method](missing.py)','',
        'The default comparison uses every triangle of the exported skin down to a fixed neck cut, plus both eye inserts. It compares all valid source rays, including the long neck visible in some colour cells. The alternative renders every triangle of the dressed file, including the rest of the skin, suit and boots. Both use identical poses, samples, depth scales, masks and limits. A low camera can see clothing in front of the chin. A full export can therefore cover more rays and be less accurate.',
        '',
        '## Where did the missed rays go?','',
        'Every missing ray belongs to one of three disjoint groups. Skin hits only the omitted lower skin. Other hits another exported part. Empty still sees no triangle in the full model. Rescued counts the subset of previously missing samples within the depth limit on that full export. Replaced counts previously covered samples whose depth changes by more than 0.001 mm in the full render. All rows use the checked ten-view exports.']
    records = []
    summary = []
    for name in SOURCES:
        for target in ('saved','direct'):
            method = 'ten-checked' if target=='saved' else 'direct-checked'
            s = scores(name,target,method)
            prior = scores(name,target,'legacy' if target=='saved' else 'directFour-checked')
            doc = why(name,target)
            for k,r in doc['views'].items():
                row = s[k]
                skin = r['parts']['Skin']['cutMiss']
                other = r['missing']-skin-r['absent']
                better = sum(v['within'] for v in r['parts'].values())
                records.append([name,target,k,r['valid'],r['missing'],skin,other,r['absent'],better,r['changed'],
                                row['depth']['within'],row['fullExport']['within']])
                if k not in (*order(target)[:4],'above','below'):
                    continue
                groups = row['byEvidence']
                old = prior[k]['byEvidence']
                supported = groups['depth']['corroborated']
                summary.append([name,target,title(target,k),f"{supported['valid']:,}",
                    pct(supported['valid']/r['valid']),pct(old['depth']['corroborated']['within']),
                    pct(supported['within']),pct(groups['local']['corroborated']['within']),
                    pct(groups['fine']['corroborated']['within']),pct(supported['coverage']),
                    num(supported['median']),num(supported['p95'])])
    csv_file(HERE/'missing.csv',['name','target','key','valid','missing','skin','other','absent',
        'withinOfMissing','changed','withinCut','withinFull'],records)
    rows = [[f'[{a}]({a}/{b}-misses.json)',b,title(b,key),
              *[f'{n:,}' for n in values[1:-2]],*[pct(n) for n in values[-2:]]]
            for a,b,key,*values in records if key in (*order(b)[:4],'above','below')]
    table(lines,['Subject','Set','View','Miss','Skin','Other','Empty','Rescued','Replaced','Cut %','Full %'],rows,3)
    lines.extend(['## Agreement where another view supports the observation','',
        'The full score includes every pixel. This second diagnostic selects the subset with corroborating evidence from at least one sufficiently different camera and no first-hit contradiction. The support decision is made on complete solver-grid cells before a fit. Its labels are expanded to the native pixel grid. The depth and error samples themselves are native. A hidden point behind another surface is inconclusive. The [classification](support.py) treats two frontal observations as a single direction.',
        '',
        'Share refers to the percentage of all valid samples in the view. Prior is the original solver for saved inputs and the checked four-view candidate for the one-portrait set. Depth, local and fine show the corresponding checked ten-view fractions in percent. Median and P95 use model mm. Corroboration is conditional on the poses and depth calibration. Shared systematic errors can survive it.'])
    table(lines,['Subject','Set','View','Supported','Share','Prior','Depth','Local','Fine','Hit','Median','P95'],summary,3)
    lines.extend(['[Full Orla support table](orla/support.csv) · [Full Arun support table](arun/support.csv)',''])
    (HERE/'missing.md').write_text(chr(10).join(lines))


if __name__=='__main__':
    verify()
    generate()
