# Reproducing the lighting review

[Results](README.md) · [General creation workflow](../../docs/photographic.md)

Run from the repository root in zsh with the existing Python environment, npm dependencies and local captures. These examples write to a fresh scratch directory to keep the archived reports intact. The saved inputs and large review files are local. This checkpoint depends on the archived pre-pass viewer in `.cache/63-start/web` and the working preview in `.cache/62-earfit/web`. Do not replace either with the release viewer.

~~~sh
set -e
export THRUM_OFFLINE=1
export MPLCONFIGDIR="$PWD/.cache/mpl"
py="$PWD/.venv/bin/python"
work=$(mktemp -d "$PWD/.cache/lighting-replay-XXXXXX")
before=.cache/63-start/web
after=.cache/62-earfit/web
assets="$after/public/characters"
old=http://127.0.0.1:5204/
live=http://127.0.0.1:5196/
echo "$work"
~~~

## Fast checks and capture planning

~~~sh
"$py" -m unittest tests/test_capture_light.py tests/test_surface_light.py tests/test_hair_crown.py tests/test_portrait_outline.py
"$py" -m unittest discover -s tests -p 'test_*.py'
npm test
node --input-type=module -e "import {build} from 'vite';await build({root:'web',build:{copyPublicDir:false,outDir:'$work/dist'}})"

"$py" scripts/audit_capture_light.py ren orla --all --out "$work/development.json"
"$py" scripts/audit_capture_light.py arun mara ivar --all --out "$work/held.json"
"$py" thrum.py create samplelight --image sources/orla/concept.png --photographic --basic --hair recipe --hair-study --shadow-retries 1 --plan
"$py" thrum.py create orla --offline --basic --hair recipe --hair-study --max-images 0 --max-studio-jobs 0 --plan
~~~

For a new person substitute an unused ID and their chosen portrait in the first plan. Keep `--plan` while checking scope. For a live run use the [creation workflow](../../docs/photographic.md) in a separate shell with the approved budget. Zero retries still enforces the screen. Existing cached inputs are reused. The audit never requests an image.

## Surface study and fixed cameras

The following stages a study on a fresh copy. The target must be an isolated Working preview under `.cache`. Use the source tree belonging to each frozen mesh. The three source roots below are specific to the saved captures in this five-head checkpoint. They are inputs to this comparison only. The clone flag is for APFS.

~~~sh
cp -cR "$before" "$work/web"
cp web/*.js web/style.css "$work/web/"
cp "$after/index.html" "$work/web/"
"$py" scripts/preview_surface.py orla arun ivar --source "$before" --target "$work/web" --inputs sources
"$py" scripts/preview_surface.py mara --source "$before" --target "$work/web" --inputs .cache/62-fair/sources
"$py" scripts/preview_surface.py ren --source "$before" --target "$work/web" --inputs .cache/62-ivory/sources
"$py" scripts/audit_surface_light.py ren orla arun ivar mara --web "$work/web" --out "$work/replay.json"
"$py" scripts/audit_surface_light.py ren orla arun ivar mara --web "$after" --out "$work/live.json"
cmp "$work/replay.json" "$work/live.json"
~~~

For the browser checks, serve the saved pre-pass viewer and the current working preview locally. Start only missing servers, each in its own terminal. The current working preview already includes the verified groom. A fresh copy of the pre-pass viewer used only for the surface replay above retains the original groom.

~~~sh
node_modules/.bin/vite .cache/63-start/web --host 127.0.0.1 --port 5204 --strictPort
node_modules/.bin/vite .cache/62-earfit/web --host 127.0.0.1 --port 5196 --strictPort
~~~

~~~sh
for i in old live; do
  url="$old"
  if [[ "$i" = live ]]; then url="$live"; fi
  "$py" scripts/inspect_layers.py ren orla arun mara ivar --url "$url" --shots face mouth --modes Albedo bare --poses Rest Smile --out "$work/$i"
  "$py" scripts/beard_pixels.py arun --url "$url" --assets "$assets" --angles 0 57 -30 --out "$work/beard-$i"
done
"$py" scripts/audit_capture_light.py ren orla arun mara ivar --renders "$work/old" "$work/live" --out "$work/flat-renders.json"
"$py" tests/verify_inspection.py ren --url "$live" --out "$work/ui-ren"
"$py" tests/verify_inspection.py arun --url "$live" --out "$work/ui-arun"
THRUM_OFFLINE=1 .venv/bin/python -u scripts/inspect_motion.py orla/Soft orla/Smile arun/Speech ren/Flat mara/Smile ivar/Flat --before http://127.0.0.1:5204/ --after http://127.0.0.1:5196/ --out "$work/review.mp4"
~~~

For additional diagnostics, select `--shots bridge nose ear` with `--modes Beauty Albedo Clay Tangent`. Use `--base-skin` on a study to bypass the comparison maps. Frame manifests record the mesh hash, camera, pose and PNG hash. The default 800 pixel crops and 110 mm lens were used for the fixed nasal measurement.

## Smile, contact and beard checks

~~~sh
"$py" scripts/inspect_smile.py orla ren arun mara ivar --assets "$assets" --viewer-root .cache/63-start --out "$work/smile-before.json"
"$py" scripts/inspect_smile.py orla ren arun mara ivar --assets "$assets" --viewer-root . --out "$work/smile-after.json"
.venv/bin/python -u scripts/check_smile_playback.py orla arun ren ivar mara --assets .cache/62-earfit/web/public/characters --levels 0 1 2 --out "$work/contacts.json"
for clip in turn speech smile; do
  "$py" scripts/check_beard_runtime.py "$assets/arun" --mode "$clip" --out "$work/runtime-$clip.json"
done
~~~

## Isolated contour and fit

Run the earlier two modules against the same capture inputs. The following short fit replay works on isolated source copies. It does not update the head in the viewer.

~~~sh
mkdir -p "$work/old-outline"
cp -n .cache/63-start/pipeline/{portrait_contour,skincam}.py "$work/old-outline/"
PYTHONPATH="$work/old-outline:$PWD/pipeline" .venv/bin/python -u -c 'import skincam,portrait_contour,runpy;print(skincam.__file__,portrait_contour.__file__);runpy.run_path("scripts/audit_portrait_outline.py",run_name="__main__")' orla ren arun mara ivar --out "$work/outline-before.json"
.venv/bin/python -u scripts/audit_portrait_outline.py orla ren arun mara ivar --out "$work/outline.json"
set -e
lab="$work/fit"
mkdir -p "$lab/sources" "$lab/.cache"
cp -cR pipeline "$lab/"
cp -cR sources/orla "$lab/sources/"
cp -cR .cache/62-quay/sources/arun "$lab/sources/"
cp -cR templates "$lab/"
for item in orla arun; do
  cp -cR ".cache/$item" "$lab/.cache/"
done
ls -ld "$lab"/sources/{arun,orla} |cut -c1-105
mkdir -p "$lab/web"
cp -cR web/*.js "$lab/web/"
cp -c package.json "$lab/"
ln -s "$PWD/node_modules" "$lab/node_modules"

PYTHONPATH="$lab/pipeline" .venv/bin/python -u - <<'PY'
from pathlib import Path
import numpy as np, json, time, sys
import character_fit as c
from multifit import Surface, Observation, HELD
from base import ROOT
assert ROOT.is_relative_to(Path('.cache').resolve()) and ROOT.name=='fit', ROOT
for n in ('orla','arun'):
 t=time.time()
 anchor=ROOT/'sources'/n
 spec=json.loads((anchor/'compact-neutral.json').read_text())
 def mesh(spec):
  fit=c.conform(n,prior=True)
  fit.v[spec['vertices']]+=np.array(spec['deltaMm'])*.01
  return fit
 original=mesh(spec)
 def held(f):
  s=Surface(f)
  return {k:Observation(f,k).equations(s,False) for k in HELD}
 previous=held(original)
 info=c.refit(n,True)
 f=mesh(json.loads((anchor/'compact-neutral.json').read_text()))
 diff=np.linalg.norm(original.v-f.v,axis=1)*100
 metrics=dict(before=previous,after=held(f),maxChangeMm=float(diff.max()),movedAboveTenth=int((diff>.1).sum()),elapsed=time.time()-t)
 print(n,metrics['maxChangeMm'],metrics['elapsed'],metrics['movedAboveTenth'])
 (ROOT/(n+'.json')).write_text(json.dumps(c.clean(metrics),indent=2))
PY
~~~

## Groom and motion

To score the delivered head, use the saved private viewer tree. The Arun groom was rebuilt in an isolated copy of the matching prior head with its original recipe. [Build and verification log](checks/63-groom-direction-run.log). The controls below keep local generation in the isolated copy. The script's publication message in the log refers to that copy.

~~~sh
(
set -e
lab="$work/groom"
test ! -e "$lab"
mkdir -p "$lab/.cache" "$lab/sources" "$lab/exports" "$lab/web/public/characters"
cp -cR pipeline scripts templates package.json "$lab/"
ln -s "$PWD/node_modules" "$lab/node_modules"
cp -cR .cache/62-quay/sources/arun "$lab/sources/"
cp -cR .cache/62-quay/exports/arun "$lab/exports/"
cp -cR .cache/62-quay/web/public/characters/{arun,catalog.json} "$lab/web/public/characters/"
cp -cR web/*.js web/*.html "$lab/web/"
.venv/bin/python -c "import json,sys;from pathlib import Path;p=Path(sys.argv[1]);(p/'original.json').write_text(json.dumps(json.loads((p/'exports/arun/hair/hair.json').read_text())['recipe']))" "$lab"

cd "$lab"
"$py" pipeline/hair.py arun --config original.json --no-blend
"$py" pipeline/hair.py arun --verify
)
"$py" scripts/hair_motion.py arun --work "$work/groom" --levels 0 1 2 --fibres --strict --out "$work/hair-motion.json"
~~~

The extra temple trial is deliberately absent from the creation code. The archived [failing trace](turn-motion.json) and [guarded trace](guarded-motion.json) preserve the case. The regression fixture in `tests/test_hair.py` exercises the underlying width rule without the rejected hairstyle.

Check all existing card widths without re-exporting any head.

~~~sh
PYTHONPATH=pipeline:scripts "$py" - "$work" <<'PY'
import sys
from pathlib import Path
from types import SimpleNamespace
import json,time
import numpy as np
from hair_cards import posed_width
from hair_skin import unpack
from exported import parse, joint_origins
from capture_set import digest
def verify(name,lod,web):
 folder=Path(web)/'public/characters'/name
 file=folder/'hair'/f'lod{lod}.glb'
 body=folder/f'lod{lod}.glb'
 meta=json.loads((folder/'hair/manifest.json').read_text())
 assert digest(file)==meta['levels'][lod]['sha256'] and digest(body)==meta['heads'][lod]
 count=meta['levels'][lod]['cards']
 v,tri,_=dict(parse(body,('Face',),neutral=True))['Face']
 head=joint_origins(body,('Head',))['Head']
 # Use the head joint as the shared origin for numerical stability.
 s=SimpleNamespace(contacts=SimpleNamespace(body=body),head=head,eye=head,tri=tri)
 points=dict(parse(file,['Locks']))['Locks'][0].reshape(count,-1,2,3).astype(float)*1000.
 delta=unpack(file,'Locks').reshape(count,-1,2,4)[:,:,0]
 offset=(points[:,:,1]-points[:,:,0])*.5
 t=time.monotonic()
 changed=posed_width(s,points.mean(2),offset,delta)
 print(name,lod,'affected',changed,'/',count,'time',round(time.monotonic()-t,2))
 return dict(id=name,level=lod,hair=digest(file),head=digest(body),count=count,changed=changed)
values=[verify(c,lod,'.cache/62-earfit/web') for c in ('orla','arun','mara','ren','ivar') for lod in range(3)]
(Path(sys.argv[1])/'card-width.json').write_text(json.dumps(values,indent=2)+'\n')
PY
~~~

## Hair coverage and portrait fit

The first pair used the saved camera from the previous review. Replay it in both viewers. On the other three heads use matching camera records from the control set. The bare reference is the control image in both fits.

~~~sh
for i in old live; do
  url="$old"
  if [[ "$i" = live ]]; then url="$live"; fi
  "$py" scripts/hair_transmission.py arun orla --url "$url" --wind .42 --lens 160 --size 1350 --angles 0 .50 1.15 -.50 -1.15 3.141592653589793 --modes all --camera-from .cache/transmission-62-calibrated-after --out "$work/transmission-$i"
  "$py" scripts/hair_transmission.py mara ren ivar --url "$url" --wind .42 --lens 160 --size 1050 --angles 0 -1.5 1.5 --modes all --camera-from .cache/transmission-63-held-control --out "$work/transmission-$i"
done
for name in arun orla; do
  "$py" scripts/hair_similarity.py "$name" "$work/transmission-old/$name/0-all-light.png" "$work/transmission-live/$name/0-all-light.png" --bare "$work/transmission-old/$name/0-bare-light.png" --labels before after --out "$work/fit-$name"
done
~~~

Compare the largest openings at both pixel locations. To check the saved measurements without launching a browser, use the archived paths below. To check a fresh run, point the two paths at the matching transmission-old and transmission-live subdirectories of the scratch directory.

~~~sh
"$py" - "$work" <<'PY'
import sys
from pathlib import Path
import cv2,json,hashlib,numpy as np
rows=[]
for name in 'arun orla mara ren ivar'.split():
 held=name not in ('arun','orla')
 paths=[Path('.cache/transmission-'+t)/name for t in (['63-held-control','63-held-E'] if held else ['62-calibrated-after','63-volE'])]
 datasets=[json.loads((p/'transmission.json').read_text()) for p in paths]
 def info(d):
  angles=list(dict.fromkeys(v['angle'] for v in d['views']))
  return {v['angle']:(angles.index(v['angle']),v) for v in d['views'] if v['mode']=='all'}
 before,after=map(info,datasets)
 def field(p,idx,v):
  f=p/f'{idx}-all.png'
  assert hashlib.sha256(f.read_bytes()).hexdigest()==v['sha256']
  a=cv2.imread(str(f),cv2.IMREAD_UNCHANGED)[:,:,3].astype('f')/255.
  n=a.shape[1]; assert a.shape[0]==n
  a=cv2.resize(a,(448,448),interpolation=cv2.INTER_AREA)
  y,x=np.ogrid[-15:16,-15:16]; r=x*x+y*y
  mask=np.float32((r>=9**2)&(r<=15**2));mask/=mask.sum()
  return n,cv2.GaussianBlur(a,(0,0),2.4),cv2.filter2D(a,-1,mask,borderType=cv2.BORDER_CONSTANT)
 for angle,(idx2,v2) in after.items():
  idx1,v1=before[angle]
  assert v1['camera']==v2['camera'],(name,angle,v1['camera'],v2['camera'])
  fields=[field(p,i,v) for p,(i,v) in zip(paths,[before[angle],after[angle]])]
  def at(v):
   if not v.get('pocket'):return
   c=v['pocket']['centerPx']
   x,y=np.rint((np.array(c)+.5)*448/fields[0][0]-.5).astype(int)
   return dict(centerPx=c,core=[round(1-float(a[y,x]),5) for n,a,b in fields],
               ring=[round(1-float(b[y,x]),5) for n,a,b in fields])
  def vals(k):return [(v.get(k) or {}).get('transmission') for v in (v1,v2)]
  data=dict(name=name,held=held,angle=angle,size=fields[0][0],interior=vals('interior'),portrait=vals('portrait'),peak=vals('pocket'),atOld=at(v1),atNew=at(v2),before=v1['sha256'],after=v2['sha256'])
  rows.append(data)
  if data['atNew'] and data['peak'][0] and data['peak'][1]>data['peak'][0] or angle==0:print(name,angle,data['interior'],data['peak'],data['atNew'])
print(sum(r['interior'][1]<r['interior'][0] for r in rows),len(rows))
(Path(sys.argv[1])/'transmission.json').write_text(json.dumps(dict(method='Pairs in before, after order. Exact same camera and pixel. Alpha blur sigma 2.4px at 448px, ring 9-15px. Larger means more background transmitted. Peak may move.',rows=rows),indent=2)+'\n')
PY
cmp "$work/transmission.json" proof/63-lighting/transmission.json
~~~

For the 2D landmark comparison, use the same pupil registration and 160 mm lens for both poses. Differences in expression and residual head alignment limit comparisons with the original portrait.

~~~sh
"$py" scripts/inspect_layers.py ren orla arun mara ivar --url "$live" --shots portrait face --poses Rest Soft --modes Beauty bare --lens 160 --label lens --out "$work/lens"
for name in ren orla arun mara ivar; do
  "$py" scripts/likeness.py "$name" "$work/lens/$name/face-Rest-Beauty.png" "$work/lens/$name/face-Soft-Beauty.png" --labels Rest Soft --out "$work/landmarks/$name"
done
~~~
