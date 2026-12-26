"""Cross-check source maps, clips, and gate hashes before issuing a verdict."""
from foundation import *
from foundation import _read_accessor
from asset import RUNTIME,MASTER
def read(name):return json.loads((OUT/(name+'.json')).read_text())
g,b=parse_glb_chunks(RUNTIME)
maps={}
for im in g['images']:
    view=g['bufferViews'][im['bufferView']]
    start=view.get('byteOffset',0)
    path=STAGE/'textures'/im['name']
    if path.exists():
        digest=hashlib.sha256(b[start:start+view['byteLength']]).hexdigest()
        assert digest==sha(path)
        maps[path.name]=digest
assert len(maps)==9
rotations={}
for action in g['animations']:
    tracks=rotations[action['name']]={}
    for channel in action['channels']:
        node=channel['target']['node']
        if node not in (6,7,88) or channel['target']['path']!='rotation':continue
        sampler=action['samplers'][channel['sampler']]
        q=_read_accessor(g,b,sampler['output']).reshape(-1,4)
        angles=Rotation.from_quat(q).as_euler('xyz',degrees=True)
        tracks[NAMES[node]]=dict(range_degrees=np.ptp(angles,axis=0),samples=len(q))
    assert all(max(tracks[k]['range_degrees'])>2 for k in ['left_eye','right_eye'])
assert rotations['Arrival']['jaw']['range_degrees'][0]>5
files=[MASTER,RUNTIME,OUT/'custom_aabb.json',OUT/'Knit_rest.obj',OUT/'Trousers_rest.obj',OUT/'hair_roots.npz',OUT/'soft_tissue.json',OUT/'garment_physics.json',OUT/'NOTICE.txt',OUT/'hero_lighting.png',OUT/'compare_m0d_vs_m1.png',OUT/'inspection.png']
for label in ['audit_blend_file','audit_runtime_package','audit_godot_bounds','deformation','edit_propagation']:
    r=read(label)
    assert r['passed'] and not r.get('reasons')
    files.append(OUT/(label+'.json'))
assert read('audit_runtime_package')['glb_audit']['structure']['sha256']==sha(RUNTIME)==read('deformation')['files']['glb']==read('plates')['sha256'][RUNTIME.name]
assert sha(MASTER)==read('deformation')['files']['blend']==read('edit_propagation')['source']
assert read('audit_godot_bounds')['tier1b_custom_aabb_applied']==len(g['meshes'])
assert read('deformation')['raw_sha256']==sha(OUT/'deformation.jsonl.gz')
dump(OUT/'verified_files.json',dict(sha256={p.name:sha(p) for p in files},stage5_embedded=maps,bone_ranges=rotations))
print(rotations)
