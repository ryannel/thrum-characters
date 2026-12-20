"""Audit one range-weight ablation on the unchanged measurements and masks."""
from collections import Counter
from common import HERE,read,sha,np
from report import order,table,title,scores,num,csv_file
from confidence_fit import location,manifest
from clay.score import certify

BANDS=('depth','local','fine')
FIELDS=(*BANDS,'joint')


def paired(a,b,base,trial):
    first=base['possible']['joint']
    last=trial['possible']['joint']
    for group in base:
        assert base[group]['valid']==trial[group]['valid']
        assert group=='possible' or not (base[group]['joint'] or trial[group]['joint'])
    assert a['sourceMissing']==b['sourceMissing']
    if 'mask' in a:
        assert a['mask']==b['mask'] and a['interior']==b['interior']
    for m,groups in [(a,base),(b,trial)]:
        unavailable=m['sourceMissing'] if 'mask' in m else 0
        assert sum(x['valid'] for x in groups.values())+unavailable==m['depth']['valid']
        assert sum(x['missing'] for x in groups.values())+unavailable==m['depth']['missing']
        assert sum(x['depth'] for x in groups.values())==m['depth']['agreeing']
    values=[]
    for field in BANDS:
        x,y=a[field],b[field]
        assert x['valid']==y['valid'] and x['tolerance']==y['tolerance']
        values.extend([x['agreeing'],y['agreeing']])
    return [a['depth']['valid']-unavailable,a['sourceMissing'],a['depth']['missing']-unavailable,b['depth']['missing']-unavailable,
            base['measuredConflict']['valid'],*values,first,last]


def main():
    rows,regional,summary,shapes,held,records,losses=[],[],[],[],[],[],[]
    total=Counter()
    for name in ('orla','arun'):
        root=HERE/name
        for kind,method in [('saved','ten-checked'),('direct','direct-checked')]:
            caption=name.title()+(' saved' if kind=='saved' else ' replacement')
            f=read(manifest(name,kind))
            a=read(root/'conflicts'/(kind+'-scores.json'))
            old=scores(name,kind,method)
            files=read(root/(kind+'-cells.json'))['views']
            j=read(root/(kind+'-joint.json'))
            assert a['baseline']==f['parent']==j['models'][method]
            assert a['program']==sha(HERE/'confidence_eval.py') and a['fit']==sha(manifest(name,kind))
            assert f['checked']['sha256']==a['glb']==f['sweep']['glb']==sha(location(name,kind).with_name('checked')/'clay.glb')
            assert f['sweep']['passed'] and not f['published'] and not a['published']
            assert a['acceptance']==certify(a['views']) and not a['acceptance']['complete']
            label={r['key']:k for k,r in files.items()}
            for i,k in enumerate(order(kind)):
                q=label[k]
                before=j['views'][q][method]
                after=a['joint'][q]
                b,r=old[k],a['views'][k]
                change=a['changes'][k]
                row=paired(b,r,before['groups'],after['groups'])
                count=row[0]
                assert row[4]==f['changes'][k]['dropped']
                for index,key in enumerate(FIELDS):
                    assert abs(change[key]-(row[6+2*index]-row[5+2*index])/count)<1e-12
                assert change['lost']-change['gained']==row[3]-row[2]
                rows.append([name,kind,k,change['lost'],change['gained'],*row])
                total.update({'lost':change['lost'],'gained':change['gained'],'deweighted':row[4]})
                for roi,ref in b['regions'].items():
                    if not ref['interior']:
                        assert r['regions'][roi]==ref
                        continue
                    test=r['regions'][roi]
                    entry=paired(ref,test,before['regions'][roi],after['regions'][roi])
                    regional.append([name,kind,k,roi,*entry])
                    if i<4:
                        for field in BANDS:
                            losses.append((test[field]['within']-ref[field]['within'],caption,
                                      title(kind,k),roi,field,ref[field]['valid'],ref[field]['within'],test[field]['within']))
                if i<4:
                    total.update({key:int(change[key]>0) for key in FIELDS})
                    summary.append([caption,title(kind,k),*[f"{100*change[key]:+.2f}" for key in FIELDS],
                                    f"{change['lost']:,}",f"{change['gained']:,}"])
            if kind=='direct':
                reference=scores(name,'saved',method)['front']
                current=a['unusedPortrait']
                values=[]
                for field in BANDS:
                    assert reference[field]['valid']==current[field]['valid']
                    values.append(f"{100*reference[field]['within']:.2f} → {100*current[field]['within']:.2f}")
                held.append([name.title(),*values])
            outlines=read(root/(kind+'-outlines.json'))
            assert outlines['cameras']==a['outline']['cameras']
            def forward(source,tag,k):
                return source['methods'][tag]['views'][k]['profile']['line19']['forwardMm']
            def width(items):
                point,=[t for t in items if t['below']==19]
                return point['width']
            start=width(read(root/'fits'/(method+'.json'))['sections']['GLB'])
            end=width(f['phases']['GLB'])
            shapes.append([caption,f'{start:.1f} → {end:.1f}',*[
                f"{forward(outlines,method,k):.2f} → {forward(a['outline'],'rejected',k):.2f}"
                for k in ('left','right')]])
            href=name+'/conflicts/'+kind
            records.append([caption,'[Fit and motion]('+href+'.json)','[Per-pixel scores]('+href+'-scores.json)'])
    keys=['person','observations','camera']
    fields=['measured','noDepth','missingBefore','missingAfter','rangeConflict',
            *[k+suffix for k in FIELDS for suffix in ('Before','After')]]
    csv_file(HERE/'confidence.csv',keys+['lost','gained']+fields,rows)
    csv_file(HERE/'confidence-regions.csv',keys+['region']+fields,regional)
    assert len(rows)==42 and len(summary)==16
    lines=['# What happens if a conflicting range loses its direct weight?', '',
        '[Study](README.md) · [Plan](confidence-protocol.md) · [Input test](cells.md) · [All views](confidence.csv) · [Regions](confidence-regions.csv)','',
        '**Keep this as a diagnostic.** Removing direct range pressure at a measured conflict improves joint agreement in '
        f"{total['joint']} of 16 main views. Only {total['depth']} improve on the original depth test, "
        f"{total['local']} on local relief and {total['fine']} on fine relief. Across all 42 cameras "
        f"the trials lose {total['lost']:,} covered rays and gain {total['gained']:,}. "
        'The export can fit other outlines better while moving further from the source surface.','',
        'The [ablation](confidence_fit.py) changes one weight in the original solve from the first range correction onwards. '
        'It targets rays that could fit all other relaxed silhouettes at some depth, but cannot fit them within the recorded range interval. '
        f"The tests flag {total['deweighted']:,} samples across the four sets. Some already have zero range weight. "
        'A packed observation retains the fraction of unflagged sites in its four-by-four footprint. '
        'At native resolution the flagged value loses its direct range term. '
        'The source depth can still affect low-pass filtering and adjacent relief. '
        'The cameras, normals, original masks, all acceptance thresholds and all denominators stay fixed. '
        'Each trial starts again from registration with the original recipe. Both people had been examined before this trial.','',
        '## Each main view after eye clearance','',
        'Changes in percentage points relative to the checked ten-view export on the same input. '
        'Joint requires the actual GLB hit to satisfy the original depth tolerance and project inside every other relaxed sheet outline. '
        'Lost and gained count changes in surface coverage on measured rays.']
    table(lines,['Input','View','Depth','Local','Fine','Joint','Lost','Gained'],summary,2)
    lines.extend(['','## Largest regional losses','','These are the lowest changes across all main views and the three error bands. '
        'Region denominators include source omissions, counted against both fits. Regions can overlap.'])
    table(lines,['Input','View','Window','Band','Pixels','Before %','After %','Change, pp'],
        [[label,k,roi,t,f'{v:,}',num(100*p),num(100*q),num(100*d)] for d,label,k,roi,t,v,p,q in sorted(losses)[:6]],4)
    lines.extend(['','## Original section and side views','',
        'Values in model mm before and after the ablation. The section and both silhouette offsets use the row 19 mm below the pupil line. '
        'Positive offsets mean the profile projects forward of its reference.'])
    table(lines,['Input','Half-relief width','Left offset','Right offset'],shapes)
    lines.extend(['','## Unused portrait measurements','',
        'The replacement fits use no close portrait depth. These percentages compare both exports in the unchanged close camera.'])
    table(lines,['Person','Depth %','Local %','Fine %'],held)
    lines.extend(['','## Audit','',
        'The [camera](confidence.csv) and [region](confidence-regions.csv) files contain counts. '
        'Divide agreeing counts by measured sites for full views, and by measured sites plus missing source values for regional scores. '
        'A missing mesh hit never agrees. The JSON files preserve per-band distributions, coherent patches, exclusions and the actual GLB hashes.'])
    table(lines,['Trial','Geometry','Evaluation'],records,3)
    lines.extend(['','The four experimental exports remain private. All four passed the same pose and swept motion checks. '
        'The [validator](checks/glb-confidence.txt) covered the four raw files and their four checked versions. '
        'See the [first fit](checks/confidence-orla.txt), [transfer](checks/confidence-others.txt) and native evaluations for '
        '[Orla saved](checks/confidence-eval-orla.txt), [Arun saved and Orla replacement](checks/confidence-eval-pair.txt) '
        'and [Arun replacement](checks/confidence-eval-direct.txt).',''])
    (HERE/'confidence.md').write_text('\n'.join(lines))
    print(len(rows),'views',len(regional),'regions',dict(total))


if __name__=='__main__':
    main()
