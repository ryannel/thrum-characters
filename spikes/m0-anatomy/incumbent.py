"""Study 94 + common 96 eyelid geometry, retimed onto the M0-B test mechanism.
This reads only the pinned geometry bank. No legacy code, textures or runtime.
"""
import numpy as np
from trial import OUT, dev, target, jaw, neutral, jaw_space
from margins import arcs, blink_pose, mates, wet_contact, cage_chart, pocket, soften_lip, lid_layers
from registration import ease
from strain import limit,refine


class Incumbent:
    def __init__(self,actor):
        self.actor=dev(actor)
        self.landmarks=target(actor)['landmarks']
        data=np.load(OUT/f'inputs/{actor}.npz')
        self.eyes={'EyeLeft':self.landmarks['left_eye'],'EyeRight':self.landmarks['right_eye']}
        self.pivot=.5*(self.landmarks['left_tmj']+self.landmarks['right_tmj'])
        self.rest={k:(data[k],data[k+'_tri']) for k in data if '_' not in k}
        self.uv={'Body':data['Body_uv']}
        self.delta={k[6:]:data[k].astype(float) for k in data if k.startswith('delta_')}
        self.tip=data['Tongue_tip']
        self.ids=data['Body_src']
        self._seat()
        self.jaw_weights={k:np.full(len(v),float(k.startswith('Lower') or k=='Tongue')) for k,(v,t) in self.rest.items()}
        # Recover an articulated split from a rig that used a linear jaw morph.
        # Keep the original tissue response after factoring out gross motion.
        v=self.rest['Body'][0]
        self.jaw_weights['Body']=np.clip(-self.delta['jawOpen'][:,2]/32,0,1)
        w=self.jaw_weights['Body']
        self.jaw_delta=jaw_space(v+self.delta['jawOpen']*.69,w,jaw(neutral(jaw=1),self.pivot),True)-v
        t=self.rest['Body'][1]
        chart=cage_chart(self.ids,t)
        self.lids,self.lips=arcs(self.ids,t)
        from scipy.sparse.csgraph import dijkstra
        hi,lo=self.lips
        d,_,near=dijkstra(chart.astype(bool),directed=False,indices=np.unique(np.r_[hi,lo]),min_only=True,return_predecessors=True)
        self.roll_sites=np.flatnonzero((d>0)&(d<=6))
        station=near[self.roll_sites]
        self.side=np.isin(station,hi[1:-1])*1.-np.isin(station,lo[1:-1])*1.
        self.from_edge=d[self.roll_sites]
        blink=v+self.delta['eyeBlinkLeft']+self.delta['eyeBlinkRight']
        r,self.blink_pairs,self.interior=blink_pose(v,t,self.ids,blink,self.eyes)
        # The first short span at either canthus rolls freely. Exact matching
        # there drags the outside of a crease through its inside.
        self.blink_pairs=[p for p in self.blink_pairs if any(p[0] in lo[2:-2] for hi,lo in self.lids)]
        self.seat_lids=lid_layers(chart,self.lids)
        rest=self.seat_lids(v,self.eyes,0)
        self.blink_delta=r-v
        # Where clearance is below the 0.75 mm rim allowance, keep the
        # canthi closer to their open configuration during the fold.
        for eye in self.eyes.values():
            clearance=np.linalg.norm(v-eye,axis=1).min()-12.
            x=abs(v[:,0]-eye[0])
            end=ease((x-11)/3.5)*ease((23.-x)/6.)
            self.blink_delta*=1.-.42*ease((.75-clearance)/.35)*end[:,None]
        v=soften_lip(chart,self.lips,rest)
        # Preserve the old mouthbag. Seat its lower wall behind the mobile
        # dental arcade and transfer jaw motion onto the attached mucosa.
        idx=pocket(chart,np.unique(np.hstack(self.lips)))
        x,y,z=(v[idx]-self.landmarks['stomion']).T
        support=ease((y-11)/13)*ease(-z/13)*ease((39-abs(x))/16)
        weight=.88*ease((y-8)/18)*ease((4-z)/12)*ease((41-abs(x))/12)
        v[idx,2]-=support*(1.6+.14*np.clip(27.+z,0.,27.))
        w[idx]+=weight*(1-w[idx])
        self.jaw_delta[idx]*=(1-weight)[:,None]
        self.rest['Body']=v,t
        p=v+self.delta['speechPress']
        # Leave the two minute commissure spans at either end free to roll.
        # A forced match at these crease tips collapses the corner triangles.
        self.seal_pairs=mates([self.lips],p)[2:-2]
        q=p+wet_contact(p,t,self.ids)
        r=limit(v,q,t,steps=150,pairs=self.seal_pairs)
        self.delta['speechPress']=refine(v,r,t,pairs=self.seal_pairs,iterations=18)-v
        self.ff=self._pressure()
        x,y,z=(v-self.landmarks['stomion']).T
        self.aa=((1-w)*np.exp(-.5*((x/18)**2+(z/8)**2+(y/11)**2)))[:,None]*[0,0,2.4]

    def _seat(self):
        """Recover shared points at the old UV splits and open the occlusion.
        Apply all scale and seating in the bind. Each arch stays perfectly
        rigid throughout the trial, with the original crowns and bite curve.
        """
        wet=self.landmarks['stomion']
        for key,(v,t) in self.rest.items():
            if key=='Body':continue
            _,source,remap=np.unique(v.round(5),axis=0,return_index=True,return_inverse=True)
            if key=='Tongue':
                q=(v[source]-wet-[0,28,-5])*[.5,.58,.48]+wet+[0,24,5.3]
                self.tip=self.tip[source]*[0,.82,.79]
            else:
                q=v[source]-wet-[0,12,0]
                if key.startswith('Lower'):q[:,2]-=.65
                q*=[.87,.92,.78]
                if key=='LowerGums':
                    q[:,2]-=np.minimum(q[:,2]+8.,0.)*.63
                    q[:,2]-=np.minimum(q[:,2]+6.,0.)*.45
                q+=wet+[0,12,0]
            self.rest[key]=q,remap[t].astype('i')

    def _pressure(self):
        # The old mouthRollLower alone cannot physically reach the upper edge.
        # Add a smooth, bounded displacement of the lower cushion in jaw space.
        import bpy  # noqa: F401
        from mathutils.bvhtree import BVHTree
        v,t=self.rest['Body']
        m=self.landmarks['stomion']
        x,y,z=(v-m).T
        active=self.jaw_weights['Body']*np.exp(-.5*((x/15)**2+(z/9)**2+(y/10)**2))
        offset=active[:,None]*[0,4.0,-2.]
        teeth=BVHTree.FromPolygons(*self.rest['UpperTeeth'],all_triangles=True)
        w=self.jaw_weights['Body']
        rolled=v+.13*self.jaw_delta+.79*self.delta['lowerTuck']+offset
        transform=jaw(neutral(jaw=.13),self.pivot)
        part=t[(active[t]>.1).any(1)]
        idx,tri=np.unique(part,return_inverse=True)
        tri=tri.reshape(-1,3)
        direction=(active*np.exp(-.5*(x/10)**2))[:,None]*np.array([0.,1.,.5])/np.sqrt(1.25)
        def hits(amount):
            skin=jaw_space(rolled[idx]+amount*direction[idx],w[idx],transform)
            return BVHTree.FromPolygons(skin,tri,all_triangles=True).overlap(teeth)
        lo,hi=0.,3.8
        if hits(lo) or not hits(hi):
            raise ValueError('FF contact exceeds its calibrated travel')
        for _ in range(18):
            mid=.5*(lo+hi)
            if hits(mid):
                hi=mid
            else:
                lo=mid
        self.ff_sites=np.unique(idx[tri[[i for i,j in hits(hi+.03)]]])
        # Overtravel compresses the cushion, never the arch. The bounded
        # component tangent to the arch rolls the surrounding tissue.
        neighbours=np.ones(len(v))
        neighbours[self.ff_sites]=0.
        self.pressure_mm=.29
        roll=active[:,None]*neighbours[:,None]*self.pressure_mm*[0,.10,-.20]
        return offset+(lo-.001)*direction+roll

    def roll(self,p,seal):
        # Open the wedge behind the contact line on both sheets of tissue,
        # without pulling any point off the common 3-D wet edge.
        hi,lo=self.lips
        x,_,z=p.T
        i=self.roll_sites
        def line(arc):
            seq=arc[np.argsort(x[arc])]
            return np.interp(x[i],x[seq],z[seq])
        delta=self.side*(z[i]-.5*(line(lo)+line(hi)))
        gap=.065*np.minimum(self.from_edge,3)
        z[i]+=self.side*np.clip(gap-delta,0.,.85)*ease((7-self.from_edge)/3)*ease((seal-.2)/.48)

    def contact(self,c):
        mass=np.ones(len(self.ids))
        if c['ff']>.999999:
            mass[self.ff_sites]=0.
        pairs=self.seal_pairs if c['seal']>.999999 else self.blink_pairs if c['blink']>.999999 else []
        return pairs,mass

    def pose(self,c):
        transform=jaw(c,self.pivot)
        v=self.rest['Body'][0]
        s=(c['smileL']+c['smileR'])*.5
        blink=c['blink']+.20*c['down']*(1-c['blink'])
        coeff=dict(mouthFunnel=.33*c['oo'],mouthPucker=.68*c['oo'],lipStretch=.22*c['aa'],
                   speechPress=c['seal'],lowerTuck=.79*c['ff'],sealSmile=.5*s,
                   mouthSmileLeft=.55*c['smileL'],mouthSmileRight=.55*c['smileR'],
                   cheekSquintLeft=.25*c['smileL'],cheekSquintRight=.25*c['smileR'])
        skin=v+c['jaw']*self.jaw_delta+c['ff']*self.ff+c['aa']*self.aa+blink*self.blink_delta
        for key,x in coeff.items():
            if x:
                skin+=x*self.delta[key]
        pos={'Body':jaw_space(skin,self.jaw_weights['Body'],transform)}
        if c['seal']>.2:
            self.roll(pos['Body'],c['seal'])
        if blink:
            pos['Body']=self.seat_lids(pos['Body'],self.eyes,blink)
        R,T=transform
        for k,(points,t) in self.rest.items():
            if k.startswith('Upper'):
                pos[k]=points
            elif k.startswith('Lower'):
                pos[k]=points@R.T+T
            elif k=='Tongue':
                move=self.tip*np.array([0.,.75*c['tongue'],.39*c['curl']+.36*c['tongue']])
                pos[k]=(points+move)@R.T+T
        return pos

def build(actor):
    return Incumbent(actor)

