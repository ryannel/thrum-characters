from foundation import *
from thrum_pipeline.gnm.openxr_drive import OpenXRBodyDriver,GNMBodyAdapter
from PIL import Image
from scipy.ndimage import gaussian_filter,map_coordinates
import shutil
for name in ['response.json','response.npy','source.npz','fibre.png','fibre_n.png','knit.png','yarn.png']:
    shutil.copyfile(BASELINE/'tmp'/name,CACHE/name)
a=dict(np.load(CACHE/'source.npz'))
f=np.load(FIT)
ad=GNMBodyAdapter()
beta=f['body_identity'].copy()
body=subject['body']
model=np.load(MODEL)
for name in ('body_000','body_001'):
    beta[list(model['identity_names']).index(name)]=body[name]
V,J=ad.evaluate_neutral(beta)
rig=ad.build_89_joint_rig(beta)
h,b=ad.compute_head_correspondence()
F=f['head_neutral_vertices'].reshape(-1,3)
# M1's pre-insert surface defines the material frame for the fit delta.
# Remove overall translation at the orbital landmarks before transfer.
g={k:m>.5 for k,m in ad.vertex_groups.items()}
base=np.load(HERO/'stage.npz')
a['v']=base['v']
a['bind']=base['bind']
ref=a['v'][b]
offset=np.median((ref-F[h])[g['eyes'][b]],axis=0)
d=np.zeros_like(a['v'])
d[b]=F[h]+offset-ref
np.save(CACHE/'identity.npy',d)
# Reintroduce a bounded band of portrait contrast as editable pigment.
# Preserve the delit Stage 5 maps verbatim. Exclude socket, mouth and silhouette.
portrait=ROOT/f'web/public/characters/{CID}/front.jpg'
assert sha(portrait)==json.loads((STAGE/'stage.json').read_text())['inputs']['input_view_0_front.jpg']
gray=np.asarray(Image.open(portrait).convert('L'),float)
assert tuple(gray.shape[::-1])==tuple(f['fit_image_wh'])
luma=np.log(.035+gray/255.)
band=gaussian_filter(luma,1.3)-gaussian_filter(luma,7.)
sample=map_coordinates(band,f['projected_uv_px'][0,h,::-1].T,order=1)
strength=g['hockey_mask'][b]*smooth(.068,.102,ref[:,2])
strength*=smooth(.008,.015,np.hypot(abs(ref[:,0])-.031,ref[:,1]-1.530))
strength*=smooth(.008,.015,np.hypot(.50*ref[:,0],ref[:,1]-1.469))
strength[g['mouth_sock'][b]|g['eye_sockets'][b]]=0
contrast=np.ones(len(a['v']))
contrast[b]=np.exp(np.clip(1.45*sample,-.42,.23)*strength)
np.save(CACHE/'contrast.npy',contrast)
np.savez(CACHE/'groups.npz',**g)
# GNM soft-build modes, tapered before the loaded hip and shoulder joints.
v=a['v']
x,y,z=v.T
delta=V-ad.evaluate_neutral(f['body_identity'])[0]
mask=smooth(.875,1.04,y)*smooth(1.34,1.25,y)*smooth(.19,.125,abs(x))
v+=delta*mask[:,None]
def broaden(points):
    x,y,z=points.T
    width=body['shoulder_span']*.5*smooth(.018,.157,abs(x))*smooth(1.015,1.205,y)*smooth(1.435,1.33,y)
    # Translate the whole arm and hand rigidly beyond the deltoid.
    width+=smooth(.198,.28,abs(x))*(body['shoulder_span']*.5-width)
    x+=np.sign(x)*width
    x+=body['waist']*x*smooth(.87,1.03,y)*smooth(1.20,1.08,y)*smooth(.26,.17,abs(x))
    neck=body['neck']*smooth(1.306,1.36,y)*smooth(1.48,1.405,y)*smooth(.125,.06,abs(x))
    x+=neck*x
    z+=neck*z
# Fit girth in the plane normal to each GNM upper arm and forearm.
# The same build coefficient controls the shoulder span and the muscle envelope.
def arm_volume(points,bind,amount):
    for joint in (9,33):
        a,b,c=bind[joint:joint+3,:3,3]
        def radial(start,end):
            d=end-start
            t=((points-start)@d)/(d@d)
            return t, points-start-t[:,None]*d
        u,r=radial(a,b)
        f,s=radial(b,c)
        blend=smooth(.82,1.15,u)
        d=r+(s-r)*blend[:,None]
        falloff=smooth(.084,.052,norm(d))*smooth(.08,.50,u)*smooth(1.05,.58,f)
        strength=amount*(1-.38*blend)
        points+=(falloff*strength)[:,None]*d
arm_volume(v,a['bind'],body['shoulder_span']*6.8)
broaden(v)
broaden(a['bind'][:,:3,3])
np.savez(CACHE/'source.npz',**a)
drv=OpenXRBodyDriver()
ch={'AA':{'jaw_drop':.65,'upper_lip_raiser':.26,'lower_lip_depressor':.35},'OO':{'lip_funneler':.70,'lip_pucker':.34,'jaw_drop':.29},'MM':{'lip_pressor':.65,'lips_toward':.6},'FF':{'lip_suck_lb':.65,'lip_suck_rb':.65,'upper_lip_raiser':.52,'jaw_drop':.16},'Smile':{'lip_corner_puller_l':.87,'lip_corner_puller_r':.65,'cheek_raiser':.38,'upper_lip_raiser':.19},'Blink':{'eyes_closed':1},'Brow':{'outer_brow_raiser':.7,'inner_brow_raiser_l':.65,'inner_brow_raiser_r':.35},'Lift':{'tongue_out':.28,'tongue_up':.24}}
for tag,channels in ch.items():
 vec=drv.make_openxr_vector({k:w for stem,w in channels.items() for k in drv.openxr_names if k==stem or k.startswith(stem+'_')})
 pca=drv.openxr_to_pca(vec)
 jf=ad.factorize_jaw_from_expression(pca,identity=beta,rig=rig)
 a[tag+'.r']=jf.jaw_rotvec_rad
 a[tag+'.t']=jf.jaw_translation
 a[tag+'.d']=jf.residual_deltas
 a[tag+'.pca']=pca
 a[tag+'.raw']=D=ad.evaluate_expression_deltas(pca)
 print(tag,'jaw',np.degrees(jf.jaw_rotvec_rad).round(2),(jf.jaw_translation*1000).round(2),'lip',*[np.round(D[g[k]].mean(0)*1000,2) for k in ('upper_lip','lower_lip')],'skin',*(x.round(2) for x in [D[:31750].min(0)*1000,D[:31750].max(0)*1000]))
np.savez(CACHE/'stage.npz',**a)
dump(OUT/'fit.json',dict(matched=len(b),offset=offset,body=body,height=np.ptp(v[:,1])*SCALE,channels=ch))
