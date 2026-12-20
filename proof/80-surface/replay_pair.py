"""One-factor replay from a named camera. Never mutate the saved controls."""
from run_pair import Pair,frame,np,CACHE,normals,range_pair,front_pair,merge,check,refine,now
import argparse


def run(person,tag,model,*,reuse=None,separate=False):
    if not tag.replace('-','').isalnum() or tag=='transfer':raise ValueError('Use an experimental name')
    p=Pair(person)
    frame(p,model)
    prefix=tag+'-'
    fn=None
    if separate:
        from separate_detail import condition
        fn=condition
    if reuse is None:
        z=range_pair(p,prefix,fn)
        source=prefix
    else:
        source='' if reuse=='transfer' else reuse+'-'
        p.q[:,2]=np.load(CACHE/(source+'paired-seedA.npy'))
        if fn:
            fn(p)
            z=refine(p,np.load(CACHE/(source+'guide-z.npy')),prefix)
        else:z=np.load(CACHE/(source+'paired-z.npy'))
    p.q[:,2]=np.load(CACHE/(source+'paired-seedA.npy'))
    normals(p)
    q,z=front_pair(p,z,prefix)
    now('front')
    m=merge(p,q,z,tag)
    card=check(p.s,p.f,p.c,m,tag)
    print('verified',card['key'])


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('person')
    args.add_argument('tag')
    args.add_argument('--model',default='paired')
    args.add_argument('--reuse')
    args.add_argument('--separate',action='store_true')
    run(**vars(args.parse_args()))

