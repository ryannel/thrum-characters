"""Generate read-only review assets and a small index for the loopback viewer.

Every image route is an explicit derivative of a measured cell or a verified
export. Missing floating-point caches can be reconstructed from their GLBs.
Only numerical views are ever exposed for a restricted atlas.
"""
from pathlib import Path
import sys
import json
from common import HERE,ROOT,CACHE,BASE,read,sha,save,np
from compare import score_file,check_export,scheduled,BANDS
from experiment import CHECKED
from render import Source,TITLES,Image,SUFFIX
from depth.rays import digest
from depth.evaluate import evaluate
from clay.score import band_spec
from turnaround.fields import measurement

WEB = CACHE/'display'
INDEX = CACHE/'index.json'
LABELS = dict(legacy='Study 75 · Validated clay',disabled='Study 75 · Depth off',off='Depth off',
              four='Four main views',poles='Four + poles',ring='Eight level views',ten='All ten views',
              solo='Old sheet only',direct='New sheet only',directOff='New sheet · Depth off',
              directFour='New sheet · Four views',alternative='New sheet + portrait',
              same='Old sheet · New depth',repeat='New sheet · Repeat depth')
SHORT = dict(front='Front',atlasFront='Front',left45='45° L',left='Left',left135='135° L',
             rear='Back',right135='135° R',right='Right',right45='45° R',above='Above',below='Below')
BAND_KEYS = ('valid','covered','missing','coverage','within','median','p95','tolerance','coveredP95','agreeing')
SIZE = 1100


def url(file):
    return '/view/'+file.relative_to(WEB).as_posix()


def variant(name,m):
    file = check_export(name,m)
    if m=='legacy':
        file = BASE/name/'clay.glb'
    return dict(label=LABELS[m.removesuffix(CHECKED)],validated=m=='legacy',
                clearance=m.endswith(CHECKED),url=f'/clay/{name}/{m}.glb',sha256=sha(file))


def preview(path,image):
    image.thumbnail((SIZE,SIZE),Image.Resampling.LANCZOS,reducing_gap=2.)
    image.save(path,quality=93,subsampling=0)
    return sha(path)


def reduce(row):
    return {k:row[k] for k in BAND_KEYS if k in row}|{
        f'{k}Patch':row[k]['largest'] for k in ('near','far','holes') if k in row}


class Display(Source):
    def values(self,key,method,channel):
        if self.buffers is None:
            return super().values(key,method,channel)
        return self.buffers[channel]

    def render_missing(self,key,method,rec):
        mesh = self.mesh(method)
        view = measurement(self.native,key,self.raw)
        hit,_,z = view.render(mesh.v,mesh.t)
        span = self.fixture.span
        limits = self.reports[method]['limits']
        stats,fields = evaluate(view,hit,z,limits['depth']['toleranceSpan']*span,
                                bands=band_spec(limits,span))
        surface = np.where(hit>=0,z,np.nan)
        if (digest(surface)!=rec['renderedDigest'] or any(stats[b]!=rec[b] for b in BANDS)):
            raise ValueError(f'Unmatched reconstruction for {method} {key}')
        self.buffers = dict(renderedMm=surface,**{SUFFIX[k]:f for k,f in fields.items()})

    def render_files(self,where,key,method,rec):
        self.buffers = None
        if 'archive' not in rec:
            self.render_missing(key,method,rec)
        imgs = {'rendered':lambda:self.depth(key,method),
                **{k:lambda k=k:self.error(key,method,k) for k in BANDS}}
        result = {k:preview(where/(k+'.jpg'),loader()) for k,loader in imgs.items()}
        self.buffers = None
        return result

    def cell(self,key,folder,methods):
        cell = folder/key
        cell.mkdir(parents=True,exist_ok=True)
        source = cell/'reference.jpg'
        z = cell/'measured.jpg'
        camera = self.camera(key)
        info = self.raw['views'][key]
        item = dict(key=key,title=self.view_title(key),short='Portrait' if key=='front' and self.close else SHORT[key],
            pose=self.reg['views'][key]['pose'],size=self.shape(key),camera=camera.record(),
            restricted=bool(self.range_only(key)),reference=url(source),measured=url(z),
            sourcePixels=info['interiorPixels'],unavailable=info['depthUnavailable'],methods={})
        if item['restricted']:
            # The geometry-only branch has no path to a colour pixel.
            bitmap = self.depth(key)
        else:
            bitmap = self.source(key)
        preview(source,bitmap)
        preview(z,self.depth(key))
        for m in methods:
            rec = self.report(m,key)
            path = cell/m
            path.mkdir(exist_ok=True)
            index = path/'preview.json'
            old = read(index) if index.exists() else {}
            seal = dict(score=sha(score_file(self.name,self.target,m)),renderer=sha(HERE/'render.py'),
                        display=sha(HERE/'display.py'),size=SIZE)
            if (old.get('seal')!=seal or not old.get('images') or
                    any(not (path/(k+'.jpg')).exists() or sha(path/(k+'.jpg'))!=value
                        for k,value in old['images'].items())):
                assets = self.render_files(path,key,m,rec)
                save(index,dict(seal=seal,images=assets))
            item['methods'][m] = dict(
                **{b:reduce(rec[b]) for b in BANDS},normal=rec['normalDegrees']['median'],
                sections={k:{b:reduce(r[b]) for b in BANDS} for k,r in rec['regions'].items()
                          if r['interior']},base=url(path)+'/')
        print(self.name,self.target,key,len(methods),'verified',flush=True)
        return item


def build(name,target):
    d = Display(name,target)
    folder = WEB/name/target
    folder.mkdir(parents=True,exist_ok=True)
    file = folder/'surface.bin'
    d.fixture.cut.astype('<u4').tofile(file)
    methods = [*scheduled(name)[target],*scheduled(name,checked=True)[target]]
    keys = ('front',*d.ring) if d.close else d.ring
    record = dict(label='Saved observations' if d.close else 'Replacement sheet',cut=url(file),
               triangles=len(d.fixture.cut),span=d.reg['span'],primary=d.main,methods=methods,
               views=[d.cell(key,folder,methods) for key in keys])
    save(folder/'preview.json',record)


def index():
    people = {}
    for name in read(HERE/'cases.json'):
        targets = {k:read(WEB/name/k/'preview.json') for k in ('saved','direct')}
        labels = {m:variant(name,m) for t in targets.values() for m in t['methods']}
        people[name] = dict(title=name.title(),targets=targets,builds=labels)
    INDEX.write_text(json.dumps(people,separators=(',',':'),allow_nan=False))
    print('Index',sha(INDEX),flush=True)


if __name__=='__main__':
    for job in sys.argv[1:]:
        if job=='index':
            index()
        else:
            name,_,target = job.partition('/')
            for key in ([target] if target else ['saved','direct']):
                build(name,key)
