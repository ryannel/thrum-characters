"""Recover unaltered native rays and audit all three co-registered images."""
from common import HERE, CACHE, ROOT, save, read, sha
from data import paths,depth_file
from turnaround.fields import audit
import sys


def native(name,cohort):
    return CACHE/name/'native'/cohort


def run(name,cohort):
    pack,atlas,fields,cal = paths(name,cohort)
    close = (ROOT/'sources'/name) if 'portrait' in read(pack/'source.json') else None
    depth = depth_file(name,cohort,fields)
    measure = audit(atlas,depth,fields/'normal.png',cal,native(name,cohort),portrait=close,packed=pack)
    save(HERE/name/(cohort+'-fields.json'),measure)


if __name__=='__main__':
    for arg in sys.argv[1:]:
        print(arg,flush=True)
        run(*arg.split('/'))
