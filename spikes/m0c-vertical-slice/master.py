"""Install the authoring master, then reopen it to add the independent Signal action."""
import bpy
import numpy as np
from mathutils import Matrix, Vector
from foundation import CACHE, OUT, PREV, NAMES, PARENT, Z, norm, dump, Rotation
from posefield import driver
from asset import Asset, MASTER, PARTS, notices
from materials import MATERIALS, material
from score import PERFORM, REPLACE, LENGTHS
from body.build import action, fcurve
from atlas import seams
from cage import quads_to_tri

def collection(name,parent):
    c=bpy.data.collections.new(name)
    parent.children.link(c)
    return c

def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    prefs=bpy.context.preferences.filepaths
    prefs.save_version=0
    prefs.file_preview_type='NONE'
    scene=bpy.context.scene
    scene.render.fps=60
    scene.render.fps_base=1
    scene.unit_settings.system='METRIC'
    scene.unit_settings.scale_length=1
    scene.frame_start=0
    scene.frame_end=LENGTHS[PERFORM]
    scene['credit']='USC ICT-FaceKit Light · MIT | NVIDIA SOMA-X · Apache-2.0 | Studio eyes · CC0. See NOTICE.txt.'
    scene['notes']='Change the Deform action to switch all body and face tracks. Hair and suit are independent objects.'
    for f,label in [(0,'Seated'),(21,'Rise'),(96,'First step'),(192,'Last step'),(221,'Address'),
                    (235,'Let'),(279,'Seal'),(310,'Out'),(356,'Smile'),(399,'Release')]:
        scene.timeline_markers.new(label,frame=f)
    return scene

def shader(name,desc):
    mat=bpy.data.materials.new(name)
    mat.diffuse_color=(*desc['color'],1)
    if name=='Skin':mat.diffuse_color=(.27,.086,.049,1.)
    if name=='Suit':mat.diffuse_color=(.015,.105,.129,1.)
    if name=='Curls':mat.diffuse_color=(.026,.009,.006,1.)
    if not mat.use_nodes:mat.use_nodes=True
    nodes=mat.node_tree.nodes
    link=mat.node_tree.links.new
    bs=nodes.get('Principled BSDF')
    bs.inputs['Base Color'].default_value=(*desc['color'],1)
    bs.inputs['Roughness'].default_value=desc['rough']
    if name=='Skin':
        bs.inputs['Subsurface Weight'].default_value=.11
        bs.inputs['Subsurface Scale'].default_value=.00135
        bs.inputs['Subsurface Radius'].default_value=(1.,.51,.29)
    elif name=='Suit':
        bs.inputs['Sheen Weight'].default_value=.14
    elif name=='Iris':
        bs.inputs['Coat Weight'].default_value=.26
        bs.inputs['Coat Roughness'].default_value=.12
    elif name=='Curls':
        bs.inputs['Anisotropic'].default_value=.45
        bs.inputs['IOR'].default_value=1.43
        bs.inputs['Specular IOR Level'].default_value=.31
    mat.use_backface_culling=not desc.get('double',False)
    def image(key,x,y):
        tex=nodes.new('ShaderNodeTexImage')
        tex.location=(x,y)
        tex.image=bpy.data.images.get(desc[key]) or bpy.data.images.load(str(CACHE/desc[key]),check_existing=True)
        if key=='normal':tex.image.colorspace_settings.name='Non-Color'
        if tex.image.packed_file is None:tex.image.pack()
        tex.image.filepath_raw='//tmp/'+desc[key]
        return tex
    if 'base' in desc:
        tex=image('base',-820,360)
        output=tex.outputs['Color']
        if desc.get('paint'):
            color=nodes.new('ShaderNodeVertexColor')
            color.layer_name='Pigment'
            color.location=(-790,580)
            mul=nodes.new('ShaderNodeMixRGB')
            mul.blend_type='MULTIPLY'
            mul.location=(-370,410)
            mul.inputs[0].default_value=1
            link(output,mul.inputs[1]);link(color.outputs['Color'],mul.inputs[2])
            output=mul.outputs[0]
        if 'alpha' in desc:
            mask=nodes.new('ShaderNodeMath')
            mask.operation='GREATER_THAN'
            mask.location=(-385,150)
            link(tex.outputs['Alpha'],mask.inputs[0])
            mask.inputs[1].default_value=desc['alpha']
            link(mask.outputs[0],bs.inputs['Alpha'])
        link(output,bs.inputs['Base Color'])
    if 'normal' in desc:
        bump=nodes.new('ShaderNodeNormalMap')
        bump.location=(-380,-120)
        bump.inputs['Strength'].default_value=desc['strength']
        link(image('normal',-820,-100).outputs['Color'],bump.inputs['Color'])
        link(bump.outputs['Normal'],bs.inputs['Normal'])
    return mat

def rig(asset,folder):
    arm=bpy.data.objects.new('Deform',bpy.data.armatures.new('Deform'))
    folder.objects.link(arm)
    bpy.context.view_layer.objects.active=arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    tails=np.load(CACHE/'source.npz')['tails']
    for i,name in enumerate(NAMES):
        m=Z@asset.bind[i]@Z.T
        bone=arm.data.edit_bones.new(name)
        length=norm(tails[i]-asset.bind[i,:3,3]) if i<70 else (.042 if name=='Jaw' else .011)
        bone.head=m[:3,3]
        bone.tail=m[:3,3]+length*m[:3,1]
        bone.align_roll(Vector(m[:3,2]))
        if i:bone.parent=arm.data.edit_bones[NAMES[PARENT[i]]]
        bone.use_connect=False
        bone.use_deform=True
        bone.bbone_segments=1
    bpy.ops.object.mode_set(mode='OBJECT')
    arm.data.display_type='STICK'
    groups={k:arm.data.collections.new(k) for k in ('Axial','Limbs','Hands','Bend and twist','Face')}
    for i,name in enumerate(NAMES):
        bone=arm.data.bones[name]
        for c in list(bone.collections):c.unassign(bone)
        group=('Axial' if i<6 else 'Face' if i>=70 else 'Hands' if 'Hand' in name else
               'Bend and twist' if ('Bend' in name or 'Twist' in name) else 'Limbs')
        groups[group].assign(bone)
        diff=np.max(abs(np.asarray(bone.matrix_local)-Z@asset.bind[i]@Z.T))
        if diff>8e-6:raise ValueError((name,diff))
    arm['Guide']='Select the Arrival or Signal action here. PSD keys follow parent-relative quaternion rotations.'
    arm['Face controls']='Face.* channels drive head-space articulation. Blink and Voice carry the tissue residuals.'
    arm.select_set(False)
    return arm

def driven(block,arm,expression,properties):
    c=block.driver_add('value')
    drv=c.driver
    drv.type='SCRIPTED'
    for name,path in properties.items():
        var=drv.variables.new()
        var.type='SINGLE_PROP'
        var.name=name
        var.targets[0].id=arm
        var.targets[0].data_path=path
    drv.expression=expression
    if not drv.is_simple_expression:raise ValueError('Unsafe expression '+expression)

def mesh(asset,k,arm,folder,mats,source):
    part=asset.parts[k]
    data=bpy.data.meshes.new(k)
    if part.q is not None:
        q=part.q.copy()
        uv=part.quv.copy()
        # A cyclic change of first loop retains the six alternate SOMA foot diagonals.
        rotate=(quads_to_tri(q).reshape(len(q),6)!=part.t.reshape(len(q),6)).any(1)
        q[rotate]=np.roll(q[rotate],-1,axis=1)
        uv[rotate]=np.roll(uv[rotate],-1,axis=1)
        polygons=q.tolist()
        if k=='Body':sharp=set(map(tuple,seams(q,uv)))
    elif k.startswith('Eye'):
        polygons=part.t.tolist()
        uv=part.uv
    else:
        polygons,uv=source[k]
    data.from_pydata((part.v@Z[:3,:3].T).tolist(),[],polygons,shade_flat=False)
    data.update()
    if data.validate():raise ValueError('Bad geometry '+k)
    layer=data.uv_layers.new(name='Surface')
    layer.data.foreach_set('uv',np.asarray(uv,'f').ravel())
    if k=='Body':
        for e in data.edges:e.use_seam=e.key in sharp
    attr=data.attributes.new('_VID','INT','POINT')
    attr.data.foreach_set('value',np.arange(len(part.v),dtype='i'))
    if part.pin is not None:
        data.attributes.new('ScalpPin','INT','POINT').data.foreach_set('value',part.pin.astype('i'))
    if part.colors is not None:
        color=data.color_attributes.new(name='Pigment',type='FLOAT_COLOR',domain='POINT')
        color.data.foreach_set('color',np.c_[part.colors,np.ones(len(part.v))].astype('f').ravel())
    obj=bpy.data.objects.new(k,data)
    folder.objects.link(obj)
    data.materials.append(mats[material(k)])
    obj.parent=arm
    for i,name in enumerate(NAMES):
        mask=np.flatnonzero(part.w[:,i]>0.)
        if not len(mask):continue
        vg=obj.vertex_groups.new(name=name)
        single=part.w[mask,i]==1.
        if single.any():vg.add(mask[single].tolist(),1.,'REPLACE')
        for idx in mask[~single]:
            vg.add([int(idx)],float(part.w[idx,i]),'REPLACE')
    skin=obj.modifiers.new('Deform · 4 weights','ARMATURE')
    skin.object=arm
    skin.use_deform_preserve_volume=False
    if not k.startswith('Eye'):
        # Non-destructive fixed diagonals match the validated triangulation.
        tri=obj.modifiers.new('Runtime diagonals','TRIANGULATE')
        tri.quad_method='FIXED'
    if k=='Body':
        obj['Join']='Seven continuous 64-quad bands. The single Surface UV has no transverse neck cut.'
        ids=asset.cage['rows'].astype('i')
        a=np.full(len(data.vertices),-1,'i')
        a[ids]=np.arange(len(ids))[:,None]
        data.attributes.new('NeckRow','INT','POINT').data.foreach_set('value',a)
    elif k=='Garment':
        data.attributes.new('SkinPoint','INT','POINT').data.foreach_set('value',asset.cloth.astype('i'))
        obj['Fallback']='Garment uses the same four influences and live PSD as the corresponding skin.'
    elif k=='Hair':
        obj['Roots']='hair_roots.npz · unsigned 32-bit triangle and pin records, offsets in glTF metres.'
    for label,delta,term in asset.shapes(k):
        if not data.shape_keys:obj.shape_key_add(name='Basis',from_mix=False)
        key=obj.shape_key_add(name=label,from_mix=False)
        key.data.foreach_set('co',np.asarray((part.v+delta)@Z[:3,:3].T,'f').ravel())
        if term:
            key.slider_min=-3.
            key.slider_max=3.
            expr,props=driver(term)
            driven(key,arm,expr,{name:f'pose.bones["{NAMES[b]}"].rotation_quaternion[{i}]'
                                 for name,(b,i) in props.items()})
        else:
            prop=asset.prop(k,label)
            driven(key,arm,'control',{'control':f'["{prop}"]'})
    return obj

def set_action(arm,asset,name):
    seq=asset.sequence(name)
    bag=action(arm,name)
    a=arm.animation_data.action
    a.use_fake_user=True
    M=Z@seq@Z.T
    for i,b in enumerate(NAMES):
        B=np.asarray(arm.data.bones[b].matrix_local)
        R=M[:,i] if not i else np.linalg.inv(M[:,PARENT[i]])@M[:,i]
        local=np.linalg.inv(B)@R@B
        q=Rotation.from_matrix(local[:,:3,:3]).as_quat(canonical=True,scalar_first=True)
        assert np.min(q[:,0])>.48
        p=arm.pose.bones[b]
        p.rotation_mode='QUATERNION'
        for j,c in enumerate(q.T):fcurve(bag,p.path_from_id('rotation_quaternion'),c,j)
        if i==0 or i>=70:
            for j,c in enumerate(local[:,:3,3].T):fcurve(bag,p.path_from_id('location'),c,j)
        elif np.max(abs(local[:,:3,3]))>.000002:raise ValueError('Detached joint '+b)
    for prop,values in asset.expression(name).items():
        fcurve(bag,f'["{prop}"]',values)
    a['sample_rate']=60
    a['purpose']='Independent replacement' if name==REPLACE else 'Rise · walk · silent line · smile'
    return a

def chair(folder):
    # Inspection furniture is deliberately outside the runtime skin collection.
    upholstery=shader('Woven graphite',dict(color=[.063,.093,.108],rough=.77))
    metal=shader('Graphite',dict(color=[.044,.051,.056],rough=.42))
    def block(k,loc,dims,radius,mat):
        v=np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])*np.asarray(dims)*.5
        f=[[0,1,3,2],[4,6,7,5],[2,3,7,6],[1,5,7,3],[0,2,6,4],[0,4,5,1]]
        m=bpy.data.meshes.new(k)
        m.from_pydata((v@Z[:3,:3].T).tolist(),[],f)
        obj=bpy.data.objects.new(k,m)
        folder.objects.link(obj)
        obj.location=Z[:3,:3]@loc
        m.materials.append(mat)
        b=obj.modifiers.new('Rounded edges','BEVEL')
        b.width=radius
        b.segments=5
        obj.modifiers.new('Normals','WEIGHTED_NORMAL')
    block('Seat',[0,.3437,-.36],[.449,.044,.362],.016,upholstery)
    block('Backrest',[0,.677,-.562],[.428,.198,.038],.017,upholstery)
    for x in (-.194,.194):
        block('Front leg',[x,.163,-.213],[.022,.326,.022],.006,metal)
        block('Back leg',[x,.302,-.515],[.022,.604,.022],.006,metal)
        block('Support',[x,.642,-.536],[.021,.17,.026],.005,metal)

def activate(name):
    arm=bpy.data.objects['Deform']
    arm.animation_data.action=bpy.data.actions[name]
    arm.animation_data.action_slot=arm.animation_data.action.slots[0]
    bpy.context.scene.frame_set(0)
    bpy.context.view_layer.update()

def build():
    asset=Asset()
    notices()
    bpy.ops.wm.open_mainfile(filepath=str(PREV/'heads/mara-ict/trial.blend'),load_ui=False,use_scripts=False)
    source={}
    for k in PARTS[1:7]:
        data=bpy.data.objects[k].data
        source[k]=([p.vertices[:] for p in data.polygons],
                   np.array([x.uv[:] for x in data.uv_layers.active.data]))
    scene=reset()
    actor=collection('Mara',scene.collection)
    folder=collection('01 · Skeleton',actor)
    skin=collection('02 · Anatomy',actor)
    style=collection('03 · Wardrobe and hair',actor)
    props=collection('Set · authoring only',scene.collection)
    arm=rig(asset,folder)
    for prop in asset.expression(PERFORM):
        arm[prop]=0.
        arm.id_properties_ui(prop).update(min=0.,max=1.,soft_min=0.,soft_max=1.)
    mats={name:shader(name,desc) for name,desc in MATERIALS.items()}
    for k in PARTS:
        mesh(asset,k,arm,style if k in ('Garment','Hair') else skin,mats,source)
    chair(props)
    set_action(arm,asset,PERFORM)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type=='VIEW_3D':
                space=area.spaces.active
                space.overlay.show_overlays=False
                space.clip_start=.001
                space.shading.color_type='MATERIAL'
                space.shading.show_cavity=True
                space.region_3d.view_distance=2.58
                space.region_3d.view_location=(0.,-.29,.83)
                space.region_3d.view_rotation=(.70091,.68196,.15176,.15274)
                space.region_3d.view_perspective='ORTHO'
    activate(PERFORM)
    arm.select_set(True)
    original=CACHE/'arrival.blend'
    bpy.ops.wm.save_as_mainfile(filepath=str(original),compress=True)
    # First action and all drivers are frozen. Only add an action to this file.
    bpy.ops.wm.open_mainfile(filepath=str(original),load_ui=False,use_scripts=False)
    arm=bpy.data.objects['Deform']
    set_action(arm,asset,REPLACE)
    activate(PERFORM)
    bpy.context.scene.frame_set(0)
    bpy.context.preferences.filepaths.save_version=0
    bpy.ops.wm.save_as_mainfile(filepath=str(MASTER),compress=True)
    print(MASTER,len(bpy.data.actions),'actions')
    bpy.ops.wm.read_factory_settings(use_empty=True)

if __name__=='__main__':build()
