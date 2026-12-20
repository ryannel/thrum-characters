"""Read the paired edit outputs and verify the source, pose, exported rig and edit."""
from common import HERE,ROOT,CACHE,read,sha,np
from experiment import variants,cohort
from compare import check_export
from edit_variants import edited_path
from report import num,table,csv_file
from band_views import MODELS,records
from intervention import FEATURES

EXTRA = ('checked','balanced','visibility','chords')
LEGEND = dict(legacy='Study 75',disabled='75 without depth',off='Depth off',four='Four',
              ring='Four + obliques',poles='Four + poles',ten='Ten',direct='Ten',
              directOff='Depth off',directFour='Four',checked='Ten, checked',balanced='Coupled',
              visibility='Visibility',chords='Directional',alternative='Replacement + close',
              solo='Original sheet only',same='Changed depth wording',repeat='Repeat depth')


def paired(name):
    folder = HERE/name/'intervention'
    source = read(HERE/'frozen.json')['design']['sources'][name]
    for m in ['legacy','disabled',*variants(name)]:
        kind = cohort(m)
        legacy = m in ('legacy','disabled')
        record = folder/(m+'.json' if legacy else m+'-variants.json')
        doc = read(record)
        assert doc['calibration']==source[kind]['calibration']
        assert doc['placement']=={k:list(v) for k,v in FEATURES.items()}
        for stage in ['raw'] if legacy else ['raw','checked']:
            if not legacy:
                assert doc['native']==source[kind]['native'] and doc['source']==kind
                assert doc['program']==sha(HERE/'edit_variants.py') and doc['adapter']==sha(HERE/'response.py')
            tag = m if stage=='raw' else m+'-checked'
            result = doc if legacy else doc[stage]
            yield kind,m,stage,result,check_export(name,tag),edited_path(name,tag),record
    for kind,method in MODELS.items():
        record = folder/(kind+'-extra.json')
        doc = read(record)
        assert doc['calibration']==source[kind]['calibration'] and doc['native']==source[kind]['native']
        assert doc['program']==sha(HERE/'response.py')
        assert doc['versions']['checked']==read(folder/(method+'-variants.json'))['checked']
        for m in EXTRA[1:]:
            before = records(name,method,m)[0]
            after = CACHE/name/'edits'/kind/m/'clay.glb'
            yield kind,m,'additional',doc['versions'][m],before,after,record


def describe(result):
    a,b = result['raised'],result['recessed']
    return [num(a['coefficient'],3),num(b['coefficient'],3),
            num(a['outputCoreMm'],3),num(b['outputCoreMm'],3),
            num(result['remoteP95Mm'],4),result['changedVisibility']]


def run():
    data = {}
    rows = []
    hashes = read(HERE/'checks/validated-exports.json')
    for name in ('orla','arun'):
        n = len(data)
        for k,m,stage,out,before,after,log in paired(name):
            assert out['base']==sha(before) and out['edited']==sha(after)
            assert all(hashes[str(p.relative_to(ROOT))]==sha(p) for p in (before,after))
            off = m in ('disabled','off','directOff')
            assert (out['base']==out['edited'])==off
            data[name,k,m,stage] = (out,log.relative_to(HERE))
            for camera in ('front','atlasFront'):
                if camera not in out:
                    continue
                view = out[camera]
                for patch in FEATURES:
                    obs = view[patch]
                    assert obs['count']>0 and obs['sigmaMm']>0
                    assert (obs['coefficient']==0)==off
                    rows.append([name,k,m,stage,camera,patch,*[obs[q] for q in (
                        'sigmaMm','count','sourceCoreMm','outputCoreMm','coefficient','residualRms','haloP95Mm')],
                        view['remoteP95Mm'],view['changedVisibility'],out['base'],out['edited']])
        print(name,len(data)-n,'paired exports')
    csv_file(HERE/'response.csv',['name','source','fit','stage','camera','patch','sigmaMm','sites','sourceCoreMm',
             'outputCoreMm','coefficient','rmsMm','haloP95Mm','remoteP95Mm','changedVisibility','base','edited'],rows)
    lines = ['# How strongly does the shape follow a depth edit?','',
      '[Study](README.md) · [Every measured patch](response.csv) · [Method key](README.md#method-key) · [Reproduction](reproduction.md)','',
      'The first four and ten-camera fits transfer much more of both patches than study 75. All depth-disabled pairs export identical bytes. '
      'The narrow recess loses more of its signal than the broad rise. Their widths, amplitudes, locations and signs differ. '
      'This test alone cannot separate those effects.','',
      '![Depth-only perturbation, saved observations](response-saved.jpg)','',
      '## What changes','',
      'Apply two smooth displacements to a separate copy of the known subdivided head. '
      'The first is a rise of 3.125 mm with σ = 6.25 mm. The second is a recess of 2.1875 mm with σ = 2.8125 mm. '
      'They lie at opposite offsets of 23.75 mm from the midline, 42.5 mm above the pupil line. '
      'Render before and after each change in the recovered cameras. Add the difference to decoded range on common valid rays. '
      'Subdivision and sampling reduce both peak values. No portrait, landmark, normal, mask or source file is edited.','',
      'The original solver repeats its own internal re-estimation. The new fits use fixed cameras and calibration. '
      'The visibility pass recomputes peer votes after the edit. The supplemental close fields remain absent on the replacement-only runs. '
      'We read the before and after GLBs and render the exposed skin and eye inserts on the common solver grid. '
      'The [two plotted](response-saved.json) [sections](response-direct.json) give the full signed samples in millimetres.','',
      'For each patch, the response coefficient is the dot product of requested and actual changes divided by the squared norm of the requested change, over a radius of two σ. '
      'A value of one means unit gain along that signal. A wrong shape can also have unit gain. The [CSV](response.csv) includes residual RMS, samples and spill into the annulus from three to four σ. '
      'Core values are means within half a σ. Remote P95 measures absolute change outside both four-σ discs. The last column counts changed hit status in the front test.','']
    header = ['Fit','Rise gain','Recess gain','Rise mm','Recess mm','Remote P95 mm','Hit changes']
    for kind,keys in [('saved',('legacy','disabled','off','four','ring','poles','ten')),
                      ('direct',('directOff','directFour','direct'))]:
        label = 'Saved observations, original close camera' if kind=='saved' else 'Replacement alone, sheet front'
        lines.extend(['## '+label,''])
        if kind=='direct':
            lines.extend(['![Depth-only perturbation, replacement inputs](response-direct.jpg)',''])
        for name in ('orla','arun'):
            items = []
            for m in (*keys,*EXTRA):
                method,stage = ((MODELS[kind],'checked') if m=='checked' else
                                (m,'additional') if m in EXTRA else (m,'raw'))
                row,path = data[name,kind,method,stage]
                items.append([f'[{LEGEND[m]}]({path})',*describe(row['front'])])
            lines.extend(['### '+name.title(),'',
                'Requested mean cores are '+num(row['front']['raised']['sourceCoreMm'],3)+' and '+
                num(row['front']['recessed']['sourceCoreMm'],3)+' mm on this export. The CSV records each pair separately.'])
            table(lines,header,items)
    lines.extend(['## Other input substitutions','',
      'Each case compares two checked GLBs with identical input files. Where available, the close portrait camera supplies the measurements. '
      'The original sheet alone uses its own front.'])
    more = []
    for (n,k,m,stage),(row,path) in data.items():
        if k not in MODELS and stage=='checked':
            more.append([n.title(),f'[{LEGEND[m]}]({path})',*describe(row['front'])])
    table(lines,['Person',*header],more,2)
    lines.extend(['## Interpretation','',
      'The visibility pass recovers more of the recess on all four sets. On the two replacement sheets the gains are 0.760 and 0.654. '
      'The [directional pass](directional.md) improves whole-view relief on all main cameras and reduces the response to both deliberate edits on all four sets. '
      'Thus a better population score can coexist with weaker transfer of a known local shape. None of the edited exports replaces an original or enters the viewer.','',
      '[First intervention](checks/interventions.txt) · [Saved follow-up](checks/edited-saved.txt) · [Replacement follow-up](checks/edited-direct.txt) · [Variant replays](checks/edited-variants.txt) · [Validation](checks/revalidation.txt)',''])
    (HERE/'response.md').write_text('\n'.join(lines))
    print(len(data),'independent before/after checks',len(rows),'regional measurements,',len(hashes),'validated GLBs')


if __name__=='__main__':
    run()
