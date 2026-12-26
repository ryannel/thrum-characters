"""Run stock package audit plus explicit, SHA-bound Godot bounds check."""
from foundation import OUT,dump,sha,sys
from thrum_pipeline.verify.glb_audit import audit_blend_file,run_gltf_validator_and_three_inspect
from thrum_pipeline.verify.godot_audit import audit_godot_glb
from thrum_pipeline.verify.package_audit import audit_runtime_package
import bpy
def run(edit=False):
    base=OUT/'edit_propagation' if edit else OUT
    glb=base/('mara_m1_edited.glb' if edit else 'mara_m1.glb')
    bounds=base/'custom_aabb.json'
    def record(name,r):
        dump(base/(name+'.json'),r)
        print(name,r['passed'],r['reasons'],flush=True)
        return r['passed'] and r['reasons']==[]
    ok=True
    if not edit:ok=record('audit_blend_file',audit_blend_file(base/'mara_m1_master.blend'))
    run_gltf_validator_and_three_inspect(glb,bounds_out_path=bounds)
    rep=audit_runtime_package(base,glb.name)
    ok &= record('audit_runtime_package',rep)
    assert all(rep[k] for k in ('godot_audit','garment_physics','soft_tissue','hair_roots'))
    ok &= record('audit_godot_bounds',audit_godot_glb(glb,bounds_path=bounds))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if not ok:raise SystemExit(1)
if __name__=='__main__':run('edit' in sys.argv)
