"""Refuse mixed code revisions during a cast replay."""
import hashlib,json
from pathlib import Path
src=Path(__file__).resolve().parent
root=src.parents[1]
out=root/'workspace/m2-full'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def freeze():
    paths=[p for p in src.iterdir() if p.suffix in ('.py','.sh','.json') and p.name not in ('sheet.py','check_cast.py')]
    paths+=[root/'spikes/m0d-gnm-master'/p for p in ('posefield.py','kinematics.py','testpose.py')]
    paths+=[root/'workspace/m0d-gnm-master/tmp'/p for p in ('response.npy','response.json')]
    data={str(p.relative_to(root)):sha(p) for p in sorted(paths)}
    record=out/'frozen.json'
    if record.exists():assert data==json.loads(record.read_text()),'Frozen sources differ'
    else:record.write_text(json.dumps(data,indent=2)+'\n')
    return sha(record)
if __name__=='__main__':print(freeze())
