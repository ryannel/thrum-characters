"""Add verified post-study candidates without rewriting the sealed study previews."""
import argparse
from common import HERE,CACHE,read,sha,save,np
from display import Display,WEB,INDEX,url,preview,reduce
from compare import BANDS,check_export
from clay.score import band_spec
from depth.evaluate import evaluate
from depth.rays import digest
from render import SUFFIX
from turnaround.fields import measurement
from refine import design

MODELS = {'saved':'ten', 'direct':'direct'}
PREVIEWS = {'bands':('Relief test',CACHE/'bands-display.json'),
            'balanced':('Coupled fit',CACHE/'balance-display.json'),
            'visibility':('Visibility test',CACHE/'visibility-display.json'),
            'chords':('Directional relief',CACHE/'chords-display.json'),
            'reserve':('Coverage correction',CACHE/'reserve-display.json'),
            'hull':('Opposing outlines',CACHE/'hull-display.json'),
            'contours':('Outline and normals',CACHE/'contour-display.json'),
            'mutual':('Joint descent',CACHE/'mutual-display.json')}


def records(name,method,trial):
    if name not in read(HERE/'cases.json') or method not in MODELS.values() or trial not in PREVIEWS:
        raise ValueError('Unlisted person or fit')
    if trial in ('visibility','chords','reserve','hull','mutual','contours'):
        from additional import records as extras
        key = next(k for k,m in MODELS.items() if m==method)
        return extras(name,key,trial)
    folder = HERE/name/trial
    directory = CACHE/name/trial/method
    if trial=='balanced':
        from paired_balance import seal,SEAL
        seal()
        policy = read(SEAL)['design']
        prefix = next(key for key,label in MODELS.items() if label==method)
        file = directory/'clay.glb'
    else:
        policy = design()
        if policy!=read(HERE/'bands-design.json')['design']:
            raise ValueError('Different relief policy')
        prefix = method+'-verified'
        file = directory/'verified/clay.glb'
    checked = read(folder/(prefix+'.json'))
    record = read(folder/(prefix+'-scores.json'))
    fit = checked.get('checked',checked)
    if (checked['design']!=policy or checked['published'] or fit['published']
            or fit.get('parent',fit.get('original'))!=sha(check_export(name,method+'-checked'))
            or not fit['after']['clear']
            or not checked['sweep']['passed'] or checked['sweep']['glb']!=checked['glb']
            or checked['glb']!=sha(file) or record['glb']!=checked['glb']
            or any(v['lost'] for v in checked['coverage'].values())):
        raise ValueError('Unverified supplementary candidate')
    return file,record,fit,checked['sweep']


def prepare(name,target,trial):
    method = MODELS[target]
    label = method+'-'+trial
    d = Display(name,target)
    file,record,_,_ = records(name,method,trial)
    if record['evidence']!=sha(d.native/'registration.json') or record['calibration']!=sha(d.cal/'cameras.json'):
        raise ValueError('Different evidence for relief test')
    d.reports[label] = record
    mesh = d.fixture.geometry(file)[0]
    span = d.fixture.span
    limits = record['limits']
    rows = {}
    for key,rec in record['views'].items():
        folder = WEB/name/target/key/label
        folder.mkdir(parents=True,exist_ok=True)
        view = measurement(d.native,key,d.raw)
        hit,_,z = view.render(*mesh)
        stats,fields = evaluate(view,hit,z,limits['depth']['toleranceSpan']*span,
                                bands=band_spec(limits,span))
        if any(stats[b]!=rec[b] for b in BANDS):
            raise ValueError('GLB read-back differs from relief test')
        d.buffers = dict(renderedMm=np.where(hit>=0,z,np.nan),**{SUFFIX[k]:f for k,f in fields.items()})
        hashes = dict(rendered=preview(folder/'rendered.jpg',d.depth(key,label)))
        for b in BANDS:
            hashes[b] = preview(folder/(b+'.jpg'),d.error(key,label,b))
        rows[key] = dict(digest=digest(d.buffers['renderedMm']),images=hashes)
        print(name,target,key,rows[key]['digest'],flush=True)
    return dict(model=record['glb'],views=rows)


def include(data):
    """Populate only fixed, hash-verified assets in an in-memory copy."""
    allowed = {}
    for kind,(title,manifest) in PREVIEWS.items():
        if manifest.exists():
            allowed.update(extend(data,kind,title,read(manifest)))
    return allowed


def extend(data,kind,title,more):
    if more['base']!=sha(INDEX):
        raise ValueError('Rebuild supplementary previews for this index')
    allowed = {}
    for name,item in data.items():
        for target,method in MODELS.items():
            label = method+'-'+kind
            file,report,_,_ = records(name,method,kind)
            images = more['people'][name][target]
            if images['model']!=sha(file):
                raise ValueError('Different GLB for relief previews')
            allowed[name,label] = file
            item['builds'][label] = dict(label=title+' · '+('Saved' if target=='saved' else 'New sheet'),
                validated=False,clearance=True,url=f'/clay/{name}/{label}.glb',sha256=report['glb'])
            group = item['targets'][target]
            group['methods'].append(label)
            for cell in group['views']:
                key = cell['key']
                rec = report['views'][key]
                folder = WEB/name/target/key/label
                for layer in ('rendered',*BANDS):
                    if sha(folder/(layer+'.jpg'))!=images['views'][key]['images'][layer]:
                        raise ValueError('Unverified map preview')
                cell['methods'][label] = dict(
                    **{b:reduce(rec[b]) for b in BANDS},normal=rec['normalDegrees']['median'],
                    sections={k:{b:reduce(r[b]) for b in BANDS} for k,r in rec['regions'].items()
                              if r['interior']},base=url(folder)+'/')
    return allowed


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument('--balanced',action='store_const',const='balanced',dest='trial')
    choice.add_argument('--visibility',action='store_const',const='visibility',dest='trial')
    choice.add_argument('--chords',action='store_const',const='chords',dest='trial')
    choice.add_argument('--reserve',action='store_const',const='reserve',dest='trial')
    choice.add_argument('--hull',action='store_const',const='hull',dest='trial')
    choice.add_argument('--mutual',action='store_const',const='mutual',dest='trial')
    choice.add_argument('--contours',action='store_const',const='contours',dest='trial')
    trial = parser.parse_args().trial or 'bands'
    data = read(INDEX)
    people = {n:{t:prepare(n,t,trial) for t in MODELS} for n in data}
    save(PREVIEWS[trial][1],dict(base=sha(INDEX),people=people))
    print('Additional checked models',len(include(data)))
