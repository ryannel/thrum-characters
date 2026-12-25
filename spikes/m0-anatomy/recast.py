"""Replace imported Blender actions using only channels present in mara.glb.

No access to fitted meshes, source poses, solver, GLB writer or reference stream.
This is the actual post-import edit exercised by portable_check.py.
"""
import math
from pathlib import Path
import bpy
import numpy as np
from mathutils import Quaternion

HERE=Path(__file__).resolve().parent
PORTABLE=HERE.parents[1]/'workspace/m0-anatomy/portable'
NAME='Recast'
FACE=('Jaw','Gaze.L','Gaze.R','Tongue.01','Tongue.02','Tongue.03','Tongue.04','Tongue.05')


def yaw(frame):
    return math.radians(9)*math.sin(math.pi*frame/60)**2


def import_glb():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version=0
    bpy.context.preferences.filepaths.file_preview_type='NONE'
    scene=bpy.context.scene
    scene.render.fps=60
    scene.frame_start,scene.frame_end=0,60
    # Keep every corner split and the original bone axes. No helper shapes.
    path=PORTABLE/'mara.glb'
    status=bpy.ops.import_scene.gltf(filepath=str(path),merge_vertices=False,
             disable_bone_shape=True,bone_heuristic='BLENDER')
    if status!={'FINISHED'}:raise ValueError('glTF import failed')
    meshes={obj.data.name:obj for obj in bpy.data.objects if obj.type=='MESH'}
    arm,=[obj for obj in bpy.data.objects if obj.type=='ARMATURE']
    return arm,meshes


def blocks(arm,meshes):
    return [arm]+[obj.data.shape_keys for obj in meshes.values() if obj.data.shape_keys]


def activate(arm,meshes,name):
    for obj in blocks(arm,meshes):
        data=obj.animation_data
        for track in data.nla_tracks:track.mute=True
        slot=data.action_slot.identifier
        data.action=bpy.data.actions[name]
        data.action_slot=data.action.slots[slot]
    bpy.context.scene.frame_set(0)
    bpy.context.view_layer.update()


def curves(action):
    out={}
    for slot in action.slots:
        bag=action.layers[0].strips[0].channelbag(slot)
        for f in bag.fcurves:out[(slot.identifier,f.data_path,f.array_index)]=f
    return out


def replace_motion(arm,meshes):
    """Twist + AA to smile in reverse + new head yaw. Action data only."""
    first=curves(bpy.data.actions['Reach_AA'])
    second=bpy.data.actions['Twist_Blink']
    reference=curves(second)
    edit=second.copy()
    edit.name=NAME
    result=curves(edit)
    if first.keys()!=result.keys():raise ValueError('Incompatible action slots')
    slot=arm.animation_data.action_slot.identifier
    head='pose.bones["Head"].rotation_quaternion'
    basis=arm.data.bones['Head'].matrix_local.to_quaternion()
    ang=[]
    for f in range(61):
        old=Quaternion([reference[slot,head,i].evaluate(f) for i in range(4)])
        turn=Quaternion((0,0,1),yaw(f))
        ang.append(old@basis.inverted()@turn@basis)
    for key,curve in result.items():
        target,path,index=key
        if target==slot and path==head:
            values=[a[index] for a in ang]
        elif any(path.startswith('pose.bones["'+k+'"]') for k in FACE) or path.startswith('key_blocks["Vowel.'):
            values=[first[key].evaluate(60-f) for f in range(61)]
        elif path.startswith('key_blocks["') and not path.startswith('key_blocks["Twist.'):
            values=[0.]*61
        else:continue
        samples=np.column_stack([np.arange(61),values]).astype('f')
        if len(curve.keyframe_points)!=len(samples):raise ValueError('Unexpected 60 Hz curve')
        curve.keyframe_points.foreach_set('co',samples.ravel())
        curve.update()
    activate(arm,meshes,NAME)
    return edit


if __name__=='__main__':
    arm,meshes=import_glb()
    replace_motion(arm,meshes)
    bpy.ops.wm.save_as_mainfile(filepath=str(PORTABLE/'recast.blend'),compress=True)

