"""Count distinct decoded levels and local code spacing at full resolution.

No pixel is removed from the numerical assessment. Report ordinary level
spacings separately from the tiny tail of antialiased background codes.
"""
from common import HERE, read, save, sha, np
from data import paths
from fields import native
from depth.rays import digest
import sys


def describe(z,valid):
    levels,mass = np.unique(z[valid],return_counts=True)
    if len(levels)<2:
        raise ValueError('Flat source')
    diff = np.diff(levels)
    # A level's local spacing is half the distance between its neighbours.
    step = (np.r_[diff[0],diff]+np.r_[diff,diff[-1]])*.5
    def percentile(r,weights):
        order = np.argsort(r)
        cumulative = np.cumsum(weights[order])
        return r[order[np.searchsorted(cumulative,cumulative[-1]*np.array([.05,.5,.95]))]].tolist()
    equal = pairs = 0
    for a,b in [(np.s_[:-1],np.s_[1:]),(np.s_[:,:-1],np.s_[:,1:])]:
        test = valid[a]&valid[b]
        equal += int(np.count_nonzero((z[a]==z[b])&test))
        pairs += int(test.sum())
    return dict(pixels=int(mass.sum()),levels=len(mass),largest=int(mass.max()),adjacent=pairs,
                flatNeighbours=equal,sameFraction=equal/pairs,
                medianCodeGapMm=float(np.median(diff)),localStepMm=percentile(step,mass),
                depthMm=percentile(levels,mass),extremesMm=[float(levels.min()),float(levels.max())])


def run(name,kind):
    folder = native(name,kind)
    data = read(folder/'registration.json')
    cal = paths(name,kind)[-1]
    if data['calibration']!=sha(cal/'cameras.json'):
        raise ValueError('Mismatched calibration')
    tolerance = read(HERE/'tolerances.json')['limits']['fine']['toleranceSpan']*read(cal/'cameras.json')['span']
    report = dict(source=sha(folder/'registration.json'),fineMm=tolerance,views={})
    for key,rec in data['views'].items():
        with np.load(folder/(key+'.npz'),allow_pickle=False) as file:
            z,valid = file['z'],file['valid']
        if digest(z)!=rec['reference'] or digest(valid)!=rec['mask']:
            raise ValueError('Changed native observations')
        row = describe(z,valid)
        report['views'][key] = row
        print(name,kind,key,row['levels'],round(row['sameFraction'],4),
              np.round(row['localStepMm'],3),round(row['medianCodeGapMm'],4),flush=True)
    save(HERE/name/(kind+'-palette.json'),report)


if __name__=='__main__':
    for job in sys.argv[1:]:
        run(*job.split('/'))
