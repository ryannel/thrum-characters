"""Short offline diagnostic for distinguishing pigment, geometry and lighting.

Fixed pupil-relative framing avoids reframing when the groom is hidden.
Use the same head, wind, lens and poses in both captures.
"""
import argparse,base64,hashlib,json
from pathlib import Path
from urllib.parse import urlparse
from playwright.sync_api import sync_playwright
from served_mesh import observe

# Offset of the centre from the eye midpoint, vertical span in mm, yaw, pitch.
FRAMES={
 'portrait':(0,0,-12,292,0,0),'three':(0,0,-38,278,-40,0),
 'side':(0,0,-60,290,89,0),'back':(0,0,-66,290,150,0),
 'top':(0,38,-62,268,-20,54),'temple':(-48,25,-20,124,-9,0),
 'part':(-38,57,-10,123,-6,9),'crown':(0,79,-51,233,6,6),
 'farSide':(0,0,-60,290,-89,0),'fringe':(-40,50,-38,130,-56,8),
 'orbit':(0,-1,0,128,0,0),'cheek':(-39,-17,-5,75,-19,0),
 'bridge':(0,-12,24,76,0,0),'nose':(0,-35,31,66,2,-17),
 'ala':(-10,-36,31,48,-34,-15),'ear':(73,-19,-82,100,83,0),
 'pinna':(72,-21,-81,71,68,0),
 'rightEar':(-73,-19,-82,100,-83,0),'jaw':(0,-88,7,128,-20,-16),
 'throat':(0,-96,-6,142,24,-44),'mouth':(0,-68,21,103,0,0),
 'face':(0,-25,0,209,0,0),'chin':(0,-78,9,142,57,0)}
DRAW="""async ({frame,mode,pose,wind,source})=>{
 const a=studio.active,h=a.obj.getObjectByName('Hair')
 if(source&&!a.info.surfaces.includes(source))throw new Error('Missing study '+source)
 if(source)await a.appearance(source,false)
 const [x,y,z,span,yaw,pitch]=frame,rad=Math.PI/180
 studio.light('Capture',mode==='left'?-68:mode==='right'?68:0)
 const c=studio.camera,t=a.eyes.clone()
 const r=.001*span/(2*Math.tan(.5*c.fov*rad))
 studio.fly(t.clone().set(t.x+x*.001,t.y+y*.001,t.z+z*.001),
   t.clone().setFromSphericalCoords(r,(90-pitch)*rad,yaw*rad),false)
 studio.debug(source||mode==='pigment'?'Albedo':['Albedo','Clay','Tangent','Normals','Flat'].includes(mode)?mode:'Beauty')
 const saved=a.surface.labialEnabled.value.clone()
 if(mode==='pigment')a.surface.labialEnabled.value.set(0,0)
 if(pose==='Rest')studio.apply({},null,1,0)
 else studio.drive(pose,undefined,1,0)
 a.hair.update(0,wind,1,false)
 a.hair.fibres=mode!=='cards'
 h.visible=!source&&!['bare','Albedo','Clay','Tangent','Normals','clean','pigment'].includes(mode)
 if(a.beard&&mode==='clean')a.beard.mesh.visible=false
 studio.lamps[0].castShadow=mode!=='clear'
 const debug={arc:'vec3(attributes.z,1.-attributes.z,loose)',guide:'bundle',
   overlap:'bundle',fibre:'vec3(1.,.34,.04)',shaft:'normalize(fibreAxis)*.5+.5'}
 const m=h.getObjectByName('Render Strands')?.material
 if(Object.hasOwn(debug,mode)&&!m)throw Error('Missing strand buffer')
 if(m){
   // In the diagnostic only, encode carrier index in R + 256*G with
   // B=255. Use the same strand cutout, then take the nearest layer.
   const vertex=m.userData.vertex??=m.vertexShader
   const guide=mode==='guide'
   if(guide&&!vertex.includes('lockOffset'))throw Error('Missing carrier data')
   const v=guide?vertex.replace('bundle=vec3(tuft.a*cut,agreement,mix(1.,lit,cut));',
     'float id=lockOffset/float(NODES);bundle=vec3(mod(id,256.),floor(id/256.),255.)/255.;'):vertex
   if(guide&&v===vertex)throw Error('Unknown strand shader')
   if(m.vertexShader!==v){m.vertexShader=v;m.needsUpdate=true}
   const base=m.userData.source??=m.fragmentShader
   const next=Object.hasOwn(debug,mode)?base.replace('#include <colorspace_fragment>',
     'gl_FragColor.rgb='+debug[mode]+';'+(guide?'gl_FragColor.a=1.;':'')):base
   if(m.fragmentShader!==next){m.fragmentShader=next;m.needsUpdate=true}
 }
 studio.render()
 a.surface.labialEnabled.value.copy(saved)
 return studio.canvas.toDataURL('image/png').split(',')[1]
}"""


def run(browser,opt,name):
    folder=opt.out/name
    folder.mkdir(exist_ok=True,parents=True)
    err=[]
    page=browser.new_page(viewport=dict(width=opt.size,height=opt.size),device_scale_factor=1)
    page.route('**/@vite/client',lambda req:req.fulfill(status=200,content_type='application/javascript',body=''))
    page.on('pageerror',lambda e:err.append(str(e)))
    page.on('console',lambda e:err.append(e.text[:1400]) if e.type=='error' else None)
    if opt.characters:
        from local_assets import mount
        mount(page,opt.characters)
    gethash=observe(page,name,opt.lod)
    query = '?test=1&hair=1&lens='+str(opt.lens)+'&c='+name+'&lod='+str(opt.lod)
    if opt.base_skin:
        query += '&skin=base'
    page.goto(opt.url.rstrip('/')+'/'+query)
    page.wait_for_function('window.ready===true',timeout=65000)
    report=dict(mesh=gethash(),name=name,lod=opt.lod,size=opt.size,wind=opt.wind,lens=opt.lens,frames={})
    report['study']=None if opt.base_skin else page.evaluate("studio.active.info.surfaceStudy||null")
    if report['mesh']!=page.evaluate('studio.active.hair.profile.heads[studio.active.level]'):
        raise ValueError('Different head')
    for shot in opt.shots:
        for pose in opt.poses:
            for mode in opt.modes:
                args=dict(frame=FRAMES[shot],mode=mode,pose=pose,wind=opt.wind,
                          source=mode if opt.studies else None)
                data=base64.b64decode(page.evaluate(DRAW,args))
                if err:raise ValueError(err[0])
                file=f'{shot}-{pose}-{mode}.png'
                (folder/file).write_bytes(data)
                report['frames'][file]=dict(args,sha256=hashlib.sha256(data).hexdigest())
        print(name,shot,flush=True)
    if err:raise ValueError(err[0])
    page.close()
    (folder/(opt.label+'.json')).write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('names',nargs='+')
    p.add_argument('--shots',choices=FRAMES,nargs='+',default=['portrait','bridge','nose','ear'])
    p.add_argument('--poses',nargs='+',default=['Rest'])
    p.add_argument('--modes',nargs='+',default=['Beauty','Albedo','Clay','Tangent'])
    p.add_argument('--studies',action='store_true',help='Use saved texture study names as modes in Albedo')
    p.add_argument('--base-skin',action='store_true',help='Use the unchanged maps on a private study')
    p.add_argument('--label',default='layers')
    p.add_argument('--lod',type=int,choices=[0,1,2],default=0)
    p.add_argument('--size',type=int,default=800)
    p.add_argument('--lens',type=int,choices=range(35,181),default=110,metavar='MM')
    p.add_argument('--wind',type=float,default=.42)
    p.add_argument('--url',default='http://127.0.0.1:5189/')
    p.add_argument('--characters',type=Path)
    p.add_argument('--out',type=Path,required=True)
    opt=p.parse_args()
    url=urlparse(opt.url)
    if url.scheme not in ('http','https') or url.hostname not in ('localhost','::1','127.0.0.1'):
        p.error('Local viewer required')
    tags=[*opt.names,*opt.modes,*opt.poses,opt.label]
    if not all(tag.isascii() and tag.replace('_','').replace('-','').isalnum() for tag in tags):
        p.error('Use letters, numbers, underscores and hyphens for subjects and frame labels')
    if not opt.studies and (set(opt.modes)-{'Albedo','Flat','Beauty','Clay','Tangent','Normals',
            'pigment','cards','bare','clean','clear','left','right','arc','overlap','fibre','shaft','guide'}):
        p.error('Unknown viewing mode')
    if any((opt.out/name/(opt.label+'.json')).exists() for name in opt.names):
        p.error('Choose a fresh manifest label to preserve the earlier frames')
    if any((opt.out/name/f'{shot}-{pose}-{mode}.png').exists()
           for name in opt.names for shot in opt.shots for pose in opt.poses for mode in opt.modes):
        p.error('Choose a fresh output directory to preserve the earlier frames')
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',headless=True,args=['--enable-webgl','--ignore-gpu-blocklist','--enable-unsafe-swiftshader'])
        for name in opt.names:run(browser,opt,name)
        browser.close()
