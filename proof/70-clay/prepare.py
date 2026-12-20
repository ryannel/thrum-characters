"""Author the two independent input sets. Only local pre-sculpt photographs are read."""
import argparse,sys,os,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'pipeline'))
os.environ['THRUM_OFFLINE']='1'
from clay.observations import pack
if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('name',help='Source folder under sources/')
    args.add_argument('--dense',action='store_true')
    a=args.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*',a.name):
        args.error('Expected a local source identifier')
    src=ROOT/'sources'/a.name
    target=ROOT/'.cache/clay70'/(a.name+('-dense' if a.dense else '-sparse'))
    atlas=ROOT/'proof/68-ten-view/flat'/a.name if a.dense else None
    pack(src,target,atlas,ROOT/'proof/69-dense'/a.name)
    print(target)
