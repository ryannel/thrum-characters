"""Only change the projected direction on the same sealed continuum tests."""
from common import HERE,CACHE,read,sha
from unittest.mock import patch
from control import DEST
import control,continue_control as cases

FOLDER=DEST/'mutual'
EXPORT=CACHE/'mutual-control'


def design():
    return dict(control=cases.manifest(),joint=True,study=sha(HERE/'mutual_control.py'))


def run():
    record=design()
    FOLDER.mkdir(exist_ok=True)
    EXPORT.mkdir(exist_ok=True)
    with (patch.object(cases,'JOINT',True),patch.object(control,'CACHE',EXPORT),
          patch.object(cases,'FOLDER',FOLDER),patch.object(cases,'CACHE',EXPORT),
          patch.object(cases,'manifest',lambda:record)):
        cases.simple()
        cases.hm()
        cases.whole()
    for name in ('head','hm','body'):
        a=read(cases.FOLDER/(name+'.json'))
        b=read(FOLDER/(name+'.json'))
        assert a['start']==b['start'] and b['design']==record
        if name=='body':
            print(name,{k:r['export']==a['fits'][k]['export'] for k,r in b['fits'].items()})
        else:
            print(name,'same clean export',a['glb']==b['glb'])


if __name__=='__main__':
    run()
