"""Calibrated native-depth votes, independent of the model being measured."""
from dataclasses import replace
from pathlib import Path
import numpy as np

from banana import sha
from clay.observations import DENSE
from clay.registration import MAIN
from depth import peers,steps
from depth.evaluate import summarize
from depth.rays import digest
from .capture import read,save
from .fields import measurement

GROUPS = ('uncertain','supported','opposed','mixed')


def witnesses(keys,count):
    """The portrait never gets a second vote as a sheet observation."""
    if count not in (4,10) or set(keys) not in (set(DENSE),set(DENSE)|{'atlasFront'}):
        raise ValueError('Expected a complete turnaround, with optional portrait')
    return tuple('atlasFront' if k=='front' and 'atlasFront' in keys else k
                 for k in (MAIN if count==4 else DENSE))


def classify(view,footprints,tolerance):
    # The colour domain has lost a one-pixel rim, so allow a diagonal
    # in addition to the half-pixel-diagonal centre quantisation in peers.
    a,b,pairs = peers.evidence(view,footprints,tolerance,rim=np.sqrt(2.))
    code = np.where(view.valid,(a>0).astype('uint8')+2*(b>0).astype('uint8'),255).astype('uint8')
    counts = {k:int(np.sum(code==i)) for i,k in enumerate(GROUPS)}
    if sum(counts.values())!=int(view.valid.sum()) or max(a.max(),b.max())>len(footprints):
        raise ValueError('Invalid native votes')
    row = dict(mask=digest(view.valid),depth=digest(view.z),code=digest(code),pairs=pairs,
               valid=sum(counts.values()),groups=counts,strong=int(((a>=2)&(b==0)).sum()))
    return row,dict(yes=a.astype('uint8'),no=b.astype('uint8'),code=code)


class Support:
    def __init__(self,folder,manifest):
        self.folder = Path(folder)
        self.manifest = manifest

    def load(self,name):
        item = self.manifest['views'][name]
        file = self.folder/(name+'.npz')
        if sha(file)!=item['file']:
            raise ValueError('Different native support')
        with np.load(file,allow_pickle=False) as rec:
            return {k:rec[k] for k in ('yes','no','code')}

    def factor(self,view):
        """Pool the native votes on the exact four-by-four solver blocks."""
        data = self.load(view.name)
        weight = steps.relative_weight(data['yes'],data['no'])
        h,w = view.valid.shape
        if abs(weight.shape[0]-4*h)>2 or abs(weight.shape[1]-4*w)>2:
            raise ValueError('Different native and fitting grids')
        padded = np.ones((4*h,4*w))
        padded[:weight.shape[0],:weight.shape[1]] = weight[:4*h,:4*w]
        return padded.reshape(h,4,w,4).mean(axis=(1,3))

    def verify(self,raw,native,limits,span,count):
        m = self.manifest
        if (m!=read(self.folder/'index.json') or m['native']!=sha(native/'registration.json')
                or m['calibration']!=raw['calibration'] or m['views'].keys()!=raw['views'].keys()
                or m['peers']!=list(witnesses(raw['views'],count))
                or m['tolerance']!=limits['depth']['toleranceSpan']*span):
            raise ValueError('Different camera set, depth support or precision')

    def measure(self,view,fields,regions,result):
        code = self.load(view.name)['code']
        row = self.manifest['views'][view.name]
        if (digest(code)!=row['code'] or not np.array_equal(code!=255,view.valid)
                or digest(view.z)!=row['depth'] or digest(view.valid)!=row['mask']):
            raise ValueError('Mismatched support observations')
        return assess(code,fields,regions,result)


def assess(code,fields,regions,result):
    """Group already measured errors. No fit weights enter these statistics."""
    supported = code==1
    output = {}
    for band,field in fields.items():
        limit = result[band]['tolerance']
        grouped = {k:summarize(field,code==i,limit,components=i==1) for i,k in enumerate(GROUPS)}
        for key in ('valid','covered','agreeing'):
            if sum(o.get(key,0) for o in grouped.values())!=result[band][key]:
                raise ValueError('Incomplete native support partition')
        parts = {}
        for role,window in regions.items():
            if window is None:
                continue
            origin,crop,selection = window
            chosen = selection & supported[crop]
            if chosen.any():
                parts[role] = summarize(field[crop],chosen,limit,components=False,origin=origin)
        output[band] = dict(groups=grouped,supportedRegions=parts)
    return output


def prepare(native,raw,folder,limits,span,count):
    """Build source-only support. A four-view fit has four witnesses, even
    when additional cameras are present for held-out measurements.
    """
    native,folder = Path(native),Path(folder)
    if raw!=read(native/'registration.json'):
        raise ValueError('Different reference measurements')
    use = witnesses(raw['views'],count)
    tolerance = limits['depth']['toleranceSpan']*span
    doc = dict(calibration=raw['calibration'],native=sha(native/'registration.json'),
               tolerance=tolerance,peers=list(use),parallaxDegrees=22.5,rimPixels=np.sqrt(2.),views={})
    folder.mkdir(parents=True,exist_ok=True)
    def observation(key):
        view = measurement(native,key,raw)
        with np.load(native/(key+'.npz'),allow_pickle=False) as data:
            domain = data['domain']
        return replace(view,foreground=domain)
    peers_by_name = {k:peers.Footprint.from_view(observation(k)) for k in use}
    for key in raw['views']:
        view = peers_by_name[key].view if key in peers_by_name else observation(key)
        row,data = classify(view,peers_by_name.values(),tolerance)
        file = folder/(key+'.npz')
        np.savez_compressed(file,**data)
        doc['views'][key] = dict(row,file=sha(file))
        print('Native depth support',key,row['groups']['supported'],'of',row['valid'],flush=True)
    save(folder/'index.json',doc)
    return Support(folder,doc)
