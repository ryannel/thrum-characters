"""Freeze depth-independent poses and range scales before comparing surfaces."""
from common import HERE, CACHE, saved, save
from clay.registration import prepare
import sys

if __name__=='__main__':
    for name in sys.argv[1:]:
        dest = CACHE/name/'registered'
        record = prepare(saved(name)[0],dest)
        save(HERE/name/'cameras.json',record)
        for k,r in record['views'].items():
            print(name,k,[round(x,2) for x in r['pose']],round(r['calibration']['scale'],2),
                  round(r['calibration']['held']['median'],2),flush=True)
