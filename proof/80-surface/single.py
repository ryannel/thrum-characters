"""Prepare ten cells of a single reviewed colour, depth and normals atlas."""
from pathlib import Path
import sys
sys.path.insert(1,str(Path(__file__).resolve().parents[1]/'78-depth'))
from atlas import approved,recipe,location
from front import ROOT,CACHE,OUT,save,read,sha,np,Source,Image
from clay import registration
from clay.observations import all_views,DENSE,jaw_support
from turnaround import capture,fields,inputs
from beard import evidence


def verify_files(plate,folder,review):
    """Require both maps to be generated from this exact colour image."""
    for role in ('depth','normal'):
        file=folder/(role+'.png')
        receipt=capture.check(file,role,plate)
        if receipt['inputs']!={plate.name:sha(plate)} or receipt.get('approvedReview')!=review:
            raise ValueError('Different source or review for '+role)


def prepare(name,seed,review,variant='hybrid'):
    if CACHE!=location(name,seed,variant):raise ValueError('Isolate the capture directory')
    plate,ref=approved(name,seed,review,variant)
    portrait=ROOT/'sources'/name/'front.png'
    maps=CACHE/'fields'
    with recipe(seed,variant):verify_files(plate,maps,review)
    pack=CACHE/'input'
    cal=CACHE/'registered'
    meta=read(portrait.parent/'recipe.json')
    with recipe(seed,variant):
        info=inputs.pack(portrait,meta,plate.parent,maps,pack,review,reference=ref)
    # Use just the first cell for the geometric prior as well as for the
    # actual rays. The original photograph only supplies provenance.
    panels,points,_=all_views(pack)
    with Image.open(plate) as im:
        rgb=np.array(im.crop(read(plate.parent/'review.json')['cells'][0]['crop']).convert('RGB'))
    front=(points+.5)*4-.5
    info['jawConfidence'],info['growth']=jaw_support(evidence(rgb,front))
    np.save(pack/'identity.npy',front,allow_pickle=False)
    info.update(identity=sha(pack/'identity.npy'),identityFrom='sheet front')
    save(pack/'source.json',info)
    print('one atlas',info['inputs'],flush=True)
    doc=registration.prepare(pack,cal)
    save(OUT/'cameras.json',doc)
    native=fields.audit(plate.parent,maps/'depth.png',maps/'normal.png',cal,CACHE/'native')
    if tuple(native['views'])!=tuple(DENSE) or 'portrait' in info:
        raise ValueError('Only the ten original sheet cells are permitted')
    save(OUT/'registration.json',native)
    save(CACHE/'source.json',dict(name=name,seed=int(seed),variant=variant,atlas=str(plate.parent.relative_to(ROOT)),
         sheet=sha(plate),review=review,registration=sha(CACHE/'native/registration.json')))
    save(OUT/'source.json',read(CACHE/'source.json'))


class Single(Source):
    def __init__(self,name):
        desc=read(CACHE/'source.json')
        self.seed=desc['seed']
        self.variant=desc.get('variant','hybrid')
        if CACHE!=location(name,self.seed,self.variant):raise ValueError('Different source directory')
        self.name,self.target=name,'single'
        self.atlas=ROOT/desc['atlas']
        self.path,self.cal,self.native=CACHE/'input',CACHE/'registered',CACHE/'native'
        self.fields=CACHE/'fields'
        sheet=capture.plate(self.atlas)
        if (desc['name']!=name or desc['sheet']!=sha(sheet) or
                desc['registration']!=sha(self.native/'registration.json') or
                desc['review']!=sha(self.atlas/'review.json')):
            raise ValueError('Turntable changed')
        with recipe(self.seed,self.variant):verify_files(sheet,self.fields,desc['review'])
        self.raw=read(self.native/'registration.json')
        self.reg=read(self.cal/'cameras.json')
        self.old=self.reg['outlineOnly']
        self.close=False
        self.front='front'
        self.views=self.ring=tuple(DENSE)
        self.main=('front','left','rear','right')
        from types import SimpleNamespace
        self.fixture=SimpleNamespace(span=self.reg['span'])
        doc=read(self.path/'source.json')
        if (self.old or read(self.atlas/'review.json')['blocked'] or
            self.raw['inputs']['sheet']!=desc['sheet'] or self.reg['review']!=desc['review']
            or self.raw['calibration']!=sha(self.cal/'cameras.json')
            or self.reg['pack']!=sha(self.path/'source.json')
            or doc.get('identityFrom')!='sheet front' or 'portrait' in doc
            or self.reg['inputs']!=self.raw['inputs'] or tuple(self.raw['views'])!=self.views
            or any(self.raw['inputs'][role]!=sha(self.fields/(role+'.png')) for role in ('depth','normal'))):
            raise ValueError('Inconsistent capture set')
        self.cells=read(self.atlas/'review.json')['cells']

    def crop(self,key,role):
        with Image.open(self.fields/(role+'.png')) as im:
            return np.array(im.crop(self.cells[self.ring.index(key)]['crop']).convert('RGB'))


if __name__=='__main__':
    prepare(*sys.argv[1:])

