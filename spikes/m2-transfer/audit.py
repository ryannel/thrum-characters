"""Run the repository audits and explicitly apply the SHA-bound culling bounds."""
from foundation import OUT,dump,sha,sys,CID
from asset import MASTER,RUNTIME,BOUNDS,PARTS
from thrum_pipeline.verify.glb_audit import audit_blend_file,run_gltf_validator_and_three_inspect
from thrum_pipeline.verify.godot_audit import audit_godot_glb
from thrum_pipeline.verify.package_audit import audit_runtime_package
from thrum_pipeline.export.lod_packager import build_m3_runtime_package,verify_clean_project_package
import bpy

def record(name,r):
    dump(OUT/(name+'.json'),r)
    print(name,r['passed'],r['reasons'],flush=True)
    return r['passed'] and r['reasons']==[]

if __name__=='__main__':
    if 'lod' in sys.argv:
        package=OUT/'package'
        build_m3_runtime_package(CID,src_dir=OUT,src_glb_name=RUNTIME.name,
            out_dir=package,release_tier='dev_m2_local')
        ok=record('clean_project',verify_clean_project_package(package))
        assert sha(package/'lod0.glb')==sha(RUNTIME)
    else:
        ok=record('audit_blend_file',audit_blend_file(MASTER))
        run_gltf_validator_and_three_inspect(RUNTIME,bounds_out_path=BOUNDS)
        rep=audit_runtime_package(OUT,RUNTIME.name)
        ok &= record('audit_runtime_package',rep)
        assert all(rep[k] for k in ('godot_audit','garment_physics','soft_tissue','hair_roots'))
        bounds=audit_godot_glb(RUNTIME,bounds_path=BOUNDS)
        ok &= record('audit_godot_bounds',bounds)
        assert bounds['tier1b_custom_aabb_applied']==len(PARTS) and not bounds['tier1b_missing_meshes']
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if not ok:raise SystemExit(1)
