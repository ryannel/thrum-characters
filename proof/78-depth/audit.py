"""Review the actual response offline. Print a digest only after the visual plate exists."""
from common import HERE, ROOT, CACHE, read, save, sha
from turnaround.admit import review
import sys

for arg in sys.argv[1:]:
    trial,_,name = arg.rpartition('/')
    trial = trial or 'orbit'
    root = CACHE/'captures'/trial/name
    source = ROOT/'sources'/name
    ref = source/'front.png'
    if trial=='metered':
        from turnaround.conditioning import conditioned
        ref = conditioned(ref,root)
    report = review(root,ref,read(source/'recipe.json'))
    save(HERE/name/(trial+'-colour.json'),report)
    for k,c in enumerate(report['cells'],1):
        print(k,c['heads'],c['light']['flags'],c['clipped'])
    print(report.get('landmarks'))
