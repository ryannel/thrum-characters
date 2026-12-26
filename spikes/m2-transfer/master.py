"""Install the authoring master, then reopen it to add the independent Signal action."""
import bpy
import numpy as np
from mathutils import Matrix, Vector
from foundation import CID, SCALE, STYLE, HAIR, CACHE, OUT, PREV, NAMES, PARENT, Z, norm, dump, Rotation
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
    scene['credit']='Google GNM Body v4 · Apache-2.0. See NOTICE.txt.'
    scene['notes']='Change the Deform action to switch all body and face tracks. Groom and wardrobe are independent objects.'
    for f,label in [(0,'Seated'),(21,'Rise'),(96,'First step'),(192,'Last step'),(221,'Address'),
                    (211,'Blink'),(248,'FF'),(268,'OO'),(283,'MM'),(305,'AA'),(332,'OO'),(356,'Smile'),(399,'Release')]:
        scene.timeline_markers.new(label,frame=f)
    return scene

def shader(name,desc):
    mat=bpy.data.materials.new(name)
    mat.diffuse_color=(*desc['color'],1)
    if name=='Skin':mat.diffuse_color=(.27,.086,.049,1.)
    if name in ('Wool','Twill'):mat.diffuse_color=(*STYLE['top' if name=='Wool' else 'legs'],1.)
    if name=='Curls':mat.diffuse_color=(*HAIR['color'],1.)
    if not mat.use_nodes:mat.use_nodes=True
    nodes=mat.node_tree.nodes
    link=mat.node_tree.links.new
    bs=nodes.get('Principled BSDF')
    bs.inputs['Base Color'].default_value=(*desc['color'],1)
    bs.inputs['Roughness'].default_value=desc['rough']
    if name=='Skin':
        bs.inputs['Specular IOR Level'].default_value=.29
        bs.inputs['Subsurface Weight'].default_value=.055
        bs.inputs['Subsurface Scale'].default_value=.00135
        bs.inputs['Subsurface Radius'].default_value=(1.,.51,.29)
    elif name in ('Wool','Twill'):
        bs.inputs['Sheen Weight'].default_value=.14
    elif name=='Iris':
        bs.inputs['Specular IOR Level'].default_value=.32;bs.inputs['Coat Weight'].default_value=.14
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
    if 'opacity' in desc:
        bs.inputs['Alpha'].default_value=desc['opacity']
        bs.inputs['Coat Weight'].default_value=1
        bs.inputs['Coat Roughness'].default_value=.06
    if 'packed' in desc:
        tex=image('packed',-810,-460)
        tex.image.colorspace_settings.name='Non-Color'
        mul=nodes.new('ShaderNodeMath')
        mul.operation='MULTIPLY'
        mul.inputs[1].default_value=desc['rough']
        link(tex.outputs['Color'],mul.inputs[0])
        link(mul.outputs[0],bs.inputs['Roughness'])
    return mat

def rig(asset,folder):
    arm=bpy.data.objects.new('Deform',bpy.data.armatures.new('Deform'))
    folder.objects.link(arm)
    bpy.context.view_layer.objects.active=arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')

    for i,name in enumerate(NAMES):
        m=Z@asset.bind[i]@Z.T
        bone=arm.data.edit_bones.new(name)
        length=.014 if ('hand' in name or i>=64) else .043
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
        group=('Axial' if i<6 else 'Face' if i in (6,7,88) else 'Hands' if 'hand' in name else
               'Bend and twist' if 'twist' in name else 'Limbs')
        groups[group].assign(bone)
        diff=np.max(abs(np.asarray(bone.matrix_local)-Z@asset.bind[i]@Z.T))
        if diff>8e-6:raise ValueError((name,diff))
    arm['Guide']='Select the Arrival or Signal action here. PSD keys follow parent-relative quaternion rotations.'
    arm['Face controls']='Face.* channels drive head-space articulation. Vowel residuals are inverse-factored against jaw rotation.'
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
    polygons=part.q.tolist()
    uv=part.quv
    if k=='Body':sharp=set(map(tuple,seams(part.q,uv)))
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
    if part.q is not None:
        # Non-destructive fixed diagonals match the validated triangulation.
        tri=obj.modifiers.new('Runtime diagonals','TRIANGULATE')
        tri.quad_method='FIXED'
    if k=='Body':
        obj['Join']='Continuous GNM native SKIN quad shell.'
        a=np.full(len(data.vertices),-1,'i')
        y=part.v[:,1]
        ids=(y>1.345)&(y<1.438)&(abs(part.v[:,0])<.102)
        a[ids]=np.rint((y[ids]-1.345)/.005).astype('i')
        data.attributes.new('NeckRow','INT','POINT').data.foreach_set('value',a)
    elif part.ids is not None:
        data.attributes.new('SkinPoint','INT','POINT').data.foreach_set('value',part.ids.astype('i'))
        pins=np.load(CACHE/(k.lower()+'.npz'))['pin_weights']
        data.attributes.new('Pin','FLOAT','POINT').data.foreach_set('value',pins.astype('f'))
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
        obj.location=Z[:3,:3]@loc*SCALE
        obj.scale=(SCALE,)*3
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
    source={}
    scene=reset()
    actor=collection(CID.title(),scene.collection)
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
        mesh(asset,k,arm,style if k in PARTS[8:] else skin,mats,source)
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
