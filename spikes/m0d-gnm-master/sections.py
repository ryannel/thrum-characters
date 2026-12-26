from foundation import *
a=dict(np.load(CACHE/'source.npz'))
b=np.load(MODEL)
g=dict(zip(b['vertex_group_names'],b['vertex_groups']>0))
v=a['v']*1000
q=a['Body.q']
for k in ('eye_sockets','mouth_sock','lower_lip','upper_lip'):
 m=g[k][:31750]
 e=edges(q);I,J=e[m[e[:,0]]&~m[e[:,1]]].T
 print(k,len(I),len(np.unique(I)),np.unique(np.bincount(I),return_counts=True),v[I].min(0),v[I].max(0))
 print('boundary',v[I[(abs(v[I,0]-(31 if k=='eye_sockets' else 0))<3)]].round(1))
for k,xx,y1,y2 in [('Body',31,1516,1550),('Body',0,1435,1486),('Tongue',0,1435,1486)]:
 t=a[k+'.ids'][tri(a[k+'.q'])]
 l,r=edges(t).T
 keep=(v[l,0]<xx)&(v[r,0]>=xx)&(v[l,1]>y1)&(v[l,1]<y2)&(v[l,2]>45)
 l,r=l[keep],r[keep]
 p=v[l]+(v[r]-v[l])*((xx-v[l,0])/(v[r,0]-v[l,0]))[:,None]
 print(k,xx)
 for i in np.argsort(p[:,1])[::2]:
    print(l[i],r[i], *p[i,1:].round(2),*[key for key in ('mouth_sock','eye_sockets','lower_lip','upper_lip') if g[key][l[i]]])
