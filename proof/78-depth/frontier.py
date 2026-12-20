"""Count valid measured rays outside the initial scaffold's projected domain."""
import sys
import numpy as np
from common import HERE,read,sha,save
from data import paths
from fields import native
from experiment import FREEZE,verify
from compare import check_export
from clay import registration,depth_fit,score
from clay.rig import Surface


def census(name,kind):
    folder,_,_,cal = paths(name,kind)
    raw,_,_,panels,reg = registration.load(folder,cal)
    fixture = score.Fixture.load(cal,reg)
    span = reg['span']
    file = check_export(name,'ten-checked' if kind=='saved' else 'direct-checked')
    model = fixture.geometry(file)[0]
    observations = depth_fit.observations(raw,panels,reg,10,depth_fit.Recipe(),native=native(name,kind))
    coarse = Surface(raw)
    v = coarse.smooth(raw)
    t = registration.head_triangles(v,coarse.tri,span)
    threshold = read(HERE/'tolerances.json')['limits']['depth']['toleranceSpan']*span
    source = registration.NativeRays(observations,native(name,kind),cal,True)
    result = dict(design=sha(FREEZE),calibration=sha(cal/'cameras.json'),export=sha(file),views={})
    for o,actual in zip(observations,source,strict=True):
        assert o.name==actual.name
        misses = o.valid&(o.render(v,t)[0]<0)
        assert not np.any(o.confidence[misses]>0.)
        hit,_,z = actual.render(*model)
        valid = actual.valid
        lost = valid&(actual.confidence==0.)
        recovered = lost&(hit>=0)
        correct = recovered&(abs(z-actual.z)<=threshold)
        # Compare with the prior silhouette itself on the same native grid.
        blank = actual.render(v,t)[0]<0
        amount = lambda m:int(np.count_nonzero(m))
        item = dict(packedValid=amount(o.valid),packedOutside=amount(misses),nativeValid=amount(valid),
            noWeight=amount(lost),noWeightOutside=amount(lost&blank),noWeightCovered=amount(recovered),
            noWeightInitiallyOutsideNowCovered=amount(recovered&blank),
            noWeightInitiallyOutsideNowWrong=amount(recovered&blank&~correct),
            noWeightAgreeing=amount(correct),noWeightMissing=amount(lost&(hit<0)),
            allMissing=amount(valid&(hit<0)))
        result['views'][o.name] = item
        print(name,kind,o.name,*[item[k] for k in ('packedOutside','noWeight',
              'noWeightInitiallyOutsideNowCovered','noWeightInitiallyOutsideNowWrong','allMissing')],flush=True)
    save(HERE/name/(kind+'-frontier.json'),result)


if __name__=='__main__':
    verify()
    for arg in sys.argv[1:]:
        census(*arg.split('/'))
