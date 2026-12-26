"""Append the recorded verifier return values to the reviewed Markdown."""
import json
from pathlib import Path
from hashlib import sha256
S=Path(__file__).resolve().parent
W=S.parents[1]/'workspace/m0c-vertical-slice'
def read(key):return json.loads((W/(key+'.json')).read_text())
def digest(path):return sha256((W/path).read_bytes()).hexdigest()
def publish(notes):
    names=('audit_blend_file','audit_glb','audit_godot_glb','deformation')
    out=[read(n) for n in names]
    master,web,godot,gate=out
    receipts=read('verified_files')
    assert all(r['passed'] for r in out)
    assert all(digest(k)==v for k,v in receipts.items())
    assert web['structure']['sha256']==godot['asset_sha256']==receipts['mara_m0c.glb']
    assert read('readback')['master']==receipts['mara_master.blend']
    assert read('readback')['glb']==receipts['mara_m0c.glb']
    assert gate['raw_sha256']==digest('deformation.jsonl.gz')
    for kind in ('clay','dressed'):
        r=read(kind)
        assert receipts[r['source']]==r['sha256'] and (W/(kind+'.png')).stat().st_size>0
    assert web['validator']['numErrors']==web['validator']['numWarnings']==0
    assert web['reload']['p99_mm']<=.4 and web['reload']['peak_mm']<=2
    for clip in gate['clips'].values():
        for stage in clip.values():
            assert stage['passed'] and stage['failed']==stage['inverted_triangles']==0 and not any(stage['hits'].values())
    path='../../workspace/m0c-vertical-slice'
    report=notes.replace('@W',path).strip()+'\n\n## Exact verification outputs\n\n'
    report+='The first three sections contain the full return values. The fourth contains the exact reduction across both stages. The [compressed JSON Lines file]('+path+'/deformation.jsonl.gz) retains every individual gate result with frame, part, triangle count, contact counts and dense comparison.\n'
    for k,data in zip(names,out):
        title=k if k!='deformation' else 'evaluate_deformation_gate · all samples'
        report+=f'\n<details>\n<summary>{title}</summary>\n\n'
        report+='[Raw JSON]('+path+'/'+k+'.json)\n\n```json\n'
        report+='{\n'+',\n'.join('  '+json.dumps(key)+': '+json.dumps(value,ensure_ascii=False,allow_nan=False)
                                   for key,value in data.items())+'\n}\n```\n\n</details>\n'
    (S/'REPORT.md').write_text(report)

if __name__=='__main__':
    publish((S/'REPORT.md').read_text().split('## Exact verification outputs')[0])
