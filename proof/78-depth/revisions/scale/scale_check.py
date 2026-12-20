"""Silhouette-only witnesses of an affine range calibration. No fitted mesh."""
from common import HERE, ROOT, sha, save, np, read
from dataclasses import replace
from pathlib import Path
import csv
import sys
from PIL import Image
from data import paths,depth_file
from fields import native
from clay.observations import component,DENSE,all_views
from depth.rays import digest,View,interior
from depth.camera import Camera
from depth.epipolar import strips,fit
from turnaround.fields import measurement,tilt,packed_support
from turnaround.capture import plate
from multifit import depth_axis
from experiment import verify,FREEZE

MAIN = DENSE[:8:2]
DIAGONAL = DENSE[1:8:2]
LABELS = ('scaffold','diagonal','perpendicular')


def witnesses(k):
    i = MAIN.index(k)
    return dict(diagonal=DIAGONAL,perpendicular=(MAIN[(i+1)%4],MAIN[(i-1)%4]))


def describe(error,include,limit,original):
    tested = include&np.isfinite(error)
    a = error[tested]
    good = tested&(abs(error)<=limit)
    before = tested&(abs(original)<=limit)
    total = int(include.sum())
    counts = dict(total=total,paired=int(tested.sum()),missing=int(total-tested.sum()),
             within=int(good.sum()),positive=int((a>limit).sum()),negative=int((a< -limit).sum()),
             lost=int((before&~good).sum()),gained=int((good&~before).sum()))
    assert sum(counts[k] for k in ('within','positive','negative','missing'))==total
    if not len(a):
        return counts
    for frac,k in ((.5,'median'),(.95,'p95')):
        rank = int(np.ceil(total*frac))-1
        counts[k] = float(np.partition(abs(a),rank)[rank]) if rank<len(a) else None
    return dict(**counts,pairedMedian=float(np.median(abs(a))),
        pairedP95=float(np.percentile(abs(a),95)),signed=float(np.median(a)))


def compare(w,proposals,limit,writer):
    rows = w.foreground|np.isfinite(w.target)
    valid = rows&~w.cropped
    deltas = {key:w.residual(p['scale'],p['bias']) for key,p in proposals.items()}
    for k in np.flatnonzero(rows):
        def number(x):
            return round(x,6) if np.isfinite(x) else ''
        writer.writerow([w.source,w.witness,w.first+k,
          int(w.foreground[k]),int(w.available[k]),int(np.isfinite(w.target[k])),
          int(w.cropped[k]),number(w.target[k]),*[number(deltas[label][k]) for label in LABELS]])
    def reports(domain):
        return {key:describe(err,domain,limit,deltas['scaffold']) for key,err in deltas.items()}
    return dict(pitch=w.pitch,sine=w.sine,rows=int(rows.sum()),cropped=int(w.cropped.sum()),
              sourceOnly=int((w.foreground&~np.isfinite(w.target)).sum()),
              witnessOnly=int((~w.foreground&np.isfinite(w.target)).sum()),
              missingDepth=int((w.foreground&~w.available&np.isfinite(w.target)).sum()),
              complete=reports(rows),uncropped=reports(valid))


def run(name,kind):
    folder,atlas,fields,cal = paths(name,kind)
    panels,_,_ = all_views(folder)
    source = native(name,kind)
    reg,registered = read(cal/'cameras.json'),read(source/'registration.json')
    assert registered['calibration']==sha(cal/'cameras.json')
    assert sha(folder/'source.json')==reg['pack']
    limit = reg['span']*read(HERE/'tolerances.json')['limits']['depth']['toleranceSpan']
    output = HERE/name/(kind+'-scale.json')
    record = dict(program=sha(Path(__file__)),protocol=sha(HERE/'scale-protocol.md'),
            calculator=sha(ROOT/'pipeline/depth/epipolar.py'),design=sha(FREEZE),
            cameras=registered['calibration'],native=sha(source/'registration.json'),
            inputs=reg['inputs'],limitMm=limit,views={})
    keys = {k:('atlasFront' if k=='front' and 'atlasFront' in reg['views'] else k) for k in DENSE}
    spec = {k:reg['views'][keys[k]] for k in DENSE}
    cameras = {k:Camera(**spec[k]['camera']) for k in DENSE}
    fits = {}
    # Fit only on the packed ranges. Neither a witness depth nor the
    # scaffold conversion is an input to either one-dimensional search.
    for k in MAIN:
        p = panels[k]
        m = interior(p.mask,2)&packed_support(source,keys[k],p.mask.shape,registered)
        src = View(k,cameras[k],p.depth,m,foreground=p.mask)
        proposals = {}
        for trial,peers in witnesses(k).items():
            proposals[trial] = fit([strips(src,key,cameras[key],panels[key].mask) for key in peers])
        old = spec[k]['calibration']
        proposals['scaffold'] = dict(scale=old['scale'],bias=old['bias'])
        fits[k] = proposals
        record['views'][k] = dict(key=keys[k],source=src.record(),fit=proposals,
              training={t:list(q) for t,q in witnesses(k).items()},normals={},witnesses={})
    masks = {}
    boxes = dict(zip(DENSE,[c['crop'] for c in read(atlas/'review.json')['cells']],strict=True))
    assert sha(plate(atlas))==reg['inputs']['sheet']
    with Image.open(plate(atlas)) as img:
        for k in DENSE[:8]:
            masks[k] = component(np.asarray(img.crop(boxes[k]).convert('RGB')).min(2)<220)
            assert digest(interior(masks[k]))==registered['views'][keys[k]]['source']
    path = depth_file(name,kind,fields)
    assert sha(path)==reg['inputs']['depth']
    with Image.open(path) as depths,output.with_suffix('.csv').open('w',newline='') as stream:
        writer = csv.writer(stream,lineterminator='\n')
        writer.writerow(['source','witness','strip','sourceMask','sourceDepth','witnessMask','cropped',
                         'targetMm',*[k+'ResidualMm' for k in LABELS]])
        for k in MAIN:
            obs = measurement(source,keys[k],registered)
            assert obs.camera.record()==cameras[k].resample(4.).record()
            raw = depth_axis(np.asarray(depths.crop(boxes[k]).convert('RGB')))
            src = replace(obs,name=k,z=raw,foreground=masks[k])
            key = keys[k]
            data = record['views'][k]
            with np.load(source/(key+'.npz'),allow_pickle=False) as rec:
                common = rec['valid']&rec['normalValid']
                rgb = rec['normal']
                assert digest(rgb)==registered['views'][key]['normal']
                # The registration audit blurs the full decoded field before
                # normalising and taking interior samples.
                normal = (rgb.astype('f')/127.5-1)*np.float32([-1,1,1])*np.float32(spec[k]['normalSigns'])
            for tag in LABELS:
                p = fits[k][tag]
                z = (raw*p['scale']+p['bias']).astype('f')
                angles = [tilt(z,common,normal,obs.camera.scale,r) for r in (.4,1.6)]
                if tag=='scaffold':
                    assert np.array_equal(z,obs.z)
                    assert angles==registered['views'][key]['slope']
                data['normals'][tag] = angles
            for peers in witnesses(k).values():
                for j in peers:
                    w = strips(src,j,cameras[j].resample(4.),masks[j])
                    data['witnesses'][j] = compare(w,fits[k],limit,writer)
                    del w
            for tag,group in [('diagonal','perpendicular'),('perpendicular','diagonal')]:
                rows = [data['witnesses'][j]['complete'] for j in witnesses(k)[group]]
                def pct(label):
                    return round(100*sum(r[label]['within'] for r in rows)/sum(r[label]['total'] for r in rows),2)
                print(name,kind,k,tag,'factor',round(fits[k][tag]['scale']/fits[k]['scaffold']['scale'],3),
                      'unused %',pct('scaffold'),pct(tag),
                      'native angles',*[round(a['degrees']['median'],2) for a in data['normals'][tag]],flush=True)
    record['rows']=sha(output.with_suffix('.csv'))
    save(output,record)


if __name__=='__main__':
    verify()
    for arg in sys.argv[1:]:
        run(*arg.split('/'))
