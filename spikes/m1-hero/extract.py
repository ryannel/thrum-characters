from foundation import *
from thrum_pipeline.gnm.openxr_drive import OpenXRBodyDriver,GNMBodyAdapter
from probe import cuts
import shutil
for name in ['response.json','response.npy','source.npz','fibre.png','fibre_n.png','knit.png','yarn.png']:
    shutil.copyfile(BASELINE/'tmp'/name,CACHE/name)
a=dict(np.load(CACHE/'source.npz'))
f=np.load(STAGE/'fit/mara_gnm_fit.npz')
ad=GNMBodyAdapter()
beta=f['body_identity']
V,J=ad.evaluate_neutral(beta)
rig=ad.build_89_joint_rig(beta)
h,b=ad.compute_head_correspondence()
F=f['head_neutral_vertices'].reshape(-1,3)
offset=np.median(V[b]-F[h],0)
v=a['v']
target=V.copy()
target[b]=F[h]+offset
translation=np.array([0,v[:,1].max()-target[:,1].max(),-.009])
target+=translation
np.save(CACHE/'proj.npy',V+translation)
blend=smooth(1.356,1.421,v[:,1])
v+=(target-v)*blend[:,None]
a['bind'][[6,7,88],:3,3]=rig.joint_positions[[6,7,88]]+translation
g={k:m>.5 for k,m in ad.vertex_groups.items()}
np.savez(CACHE/'groups.npz',**g)
print('match',len(b),translation,v.max(0),a['bind'][[6,7,88],:3,3])
for k in ['mouth_sock','eye_sockets','lower_lip','upper_lip','eyes','irises','teeth','tongue','left_brow_region','ears']:
 p=v[g[k]]*1000
 print(k,len(p),p.min(0).round(2),p.max(0).round(2))
for k in SCHEMA['parts']:
 p=v[a[k+'.ids']]*1000
 print(k,p.min(0).round(2),p.max(0).round(2))
cuts({k:(v[a[k+'.ids']],tri(a[k+'.q'])) for k in SCHEMA['parts']})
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
dump(OUT/'fit.json',dict(matched=len(b),offset=offset,translation=translation,height=np.ptp(v[:,1]),channels=ch))
