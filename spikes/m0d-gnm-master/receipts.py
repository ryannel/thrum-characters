"""Append unmodified final gate returns after visual review. Refuse mismatched evidence."""
from pathlib import Path
import hashlib,json
s=Path(__file__).resolve().parent
w=s.parents[1]/'workspace/m0d-gnm-master'
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def get(k):return json.loads((w/(k+'.json')).read_text())
def finalize():
    base=get('verified_files')
    assert all(digest(w/k)==v for k,v in base.items())
    d=get('deformation')
    assert d['files']['blend']==get('readback')['master']==get('clay')['sha256']==base['mara_gnm_master.blend']
    assert d['files']['glb']==get('readback')['glb']==get('dressed')['sha256']==base['mara_gnm.glb']
    assert d['files']['glb']==get('compare_vs_m0c')['inputs']['D']==get('audit_godot_glb')['asset_sha256']==get('audit_glb')['structure']['sha256']
    assert d['raw_sha256']==digest(w/'deformation.jsonl.gz')
    assert get('contract')['files']==[d['files']['blend'],d['files']['glb']]
    assert all(x['passed'] for x in get('readback')['clips'].values())
    assert get('hair')['pins_sha256']==digest(w/'hair_roots.npz')
    rep=s/'REPORT.md'
    result=rep.read_text().split('## Exact gate outputs')[0].rstrip()+'\n\n## Exact gate outputs\n'
    for k in ('audit_blend_file','audit_glb','audit_godot_glb','deformation'):
        assert get(k)['passed']
        path=w/(k+'.json')
        result+='\n<details>\n<summary>'+k+'</summary>\n\n[JSON](../../workspace/m0d-gnm-master/'+path.name+')\n\n```json\n'+path.read_text().rstrip()+'\n```\n\n</details>\n'
    rep.write_text(result)
    print('Verified',base)
if __name__=='__main__':finalize()
