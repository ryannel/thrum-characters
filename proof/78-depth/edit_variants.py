"""Apply one common intervention to every registered variant and checked export."""
from common import HERE,CACHE,read,sha,save
from response import changes,measure
from intervention import FEATURES,intervention
from experiment import variants,cohort,verify
from compare import check_export
from clay import depth_fit
from sculpt import finish
from render import Source
from band_views import MODELS
import sys


def edited_path(name,method):
    kind = cohort(method)
    parent = CACHE/name
    if method.endswith('-checked'):
        if method.removesuffix('-checked')==MODELS.get(kind):
            return parent/'edits'/kind/'checked/clay.glb'
        return parent/'variants'/method/'clay.glb'
    if method in ('off','four','ten','legacy','disabled'):
        return parent/'control'/method/'clay.glb'
    if kind=='direct':
        return parent/'edits'/kind/method/'clay.glb'
    return parent/'variants'/method/'clay.glb'


def run(name,method):
    if method not in variants(name):
        raise ValueError('Unlisted variant')
    kind = cohort(method)
    print(name,method,kind,flush=True)
    s = Source(name,kind)
    before = check_export(name,method)
    original = read(before.with_name('report.json'))
    after = edited_path(name,method)
    values,diag,panels,reg = intervention(s.path,s.cal)
    checked = edited_path(name,method+'-checked')
    doc = dict(calibration=sha(s.cal/'cameras.json'),native=sha(s.native/'registration.json'),
               perturbations=diag,placement=FEATURES,program=sha(HERE/'edit_variants.py'),
               adapter=sha(HERE/'response.py'),source=kind,method=method)
    if kind in MODELS:
        pilot = read(HERE/name/'intervention'/(kind+'-extra.json'))
        assert pilot['perturbations']==diag and pilot['calibration']==doc['calibration']
    previous = None
    if kind=='direct':
        previous = pilot['versions'][method]
    elif method in ('off','four','ten'):
        previous = read(HERE/name/'intervention'/(method+'.json'))
        assert previous['maps']==diag
    if previous:
        assert previous['edited']==sha(after)
    else:
        recipe = depth_fit.Recipe(**original['recipe'])
        with changes(s,values):
            revised = depth_fit.fit(s.path,s.cal,after,count=len(original['views'])-int(s.close),
                                    native=s.native,recipe=recipe)
        for k in ('inputs','native','calibration','recipe'):
            assert revised[k]==original[k]
    doc['raw'] = measure(s,values,panels,before,after)
    if previous:
        assert all(previous[k]==v for k,v in doc['raw'].items())
    if method!=MODELS.get(kind):
        eye = finish.fit(after,s.cal,checked)
        assert eye['after']['clear'] and not eye['published']
    else:
        assert pilot['versions']['checked']['edited']==sha(checked)
    doc['checked'] = measure(s,values,panels,check_export(name,method+'-checked'),checked)
    if method==MODELS.get(kind):
        assert pilot['versions']['checked']==doc['checked']
    if not original['recipe']['use_depth']:
        assert all(doc[k]['base']==doc[k]['edited'] for k in ('raw','checked'))
    save(HERE/name/'intervention'/(method+'-variants.json'),doc)
    print(name,method,'verified',doc['checked']['edited'],flush=True)


if __name__=='__main__':
    verify()
    for arg in sys.argv[1:]:
        person,_,item = arg.partition('/')
        for key in [item] if item else variants(person):
            run(person,key)
