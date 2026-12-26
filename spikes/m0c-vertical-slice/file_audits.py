"""Run the three stock audits from the repository root and retain full reports."""
import os
from foundation import OUT,CACHE,dump,sha
from thrum_pipeline import verify

def record(name,result):
    dump(OUT/(name+'.json'),result)
    print(name,result['passed'],result['reasons'],flush=True)
    if 'reload' in result:print(result['reload'],flush=True)
    return result['passed']

if __name__=='__main__':
    ok=record('audit_blend_file',verify.audit_blend_file("workspace/m0c-vertical-slice/mara_master.blend"))
    ok &= record('audit_glb',verify.audit_glb("workspace/m0c-vertical-slice/mara_m0c.glb",check_blender_three_reload=True,bounds_out_path="workspace/m0c-vertical-slice/custom_aabb.json"))
    home=CACHE/'home'
    home.mkdir(exist_ok=True)
    os.environ['HOME']=str(home)
    ok &= record('audit_godot_glb',verify.audit_godot_glb("workspace/m0c-vertical-slice/mara_m0c.glb",bounds_path="workspace/m0c-vertical-slice/custom_aabb.json"))
    dump(OUT/'verified_files.json',{k:sha(OUT/k) for k in ('mara_master.blend','mara_m0c.glb','custom_aabb.json')})
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if not ok:raise SystemExit(1)
