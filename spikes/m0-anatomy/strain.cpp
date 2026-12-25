// Local corrective solve. Keep the commanded pose, redistribute excess strain
// along the actual mesh tangents. No changes to rest coordinates or topology.
#include <algorithm>
#include <cmath>
#include <vector>
struct D {
    double x,y,z;
    D operator+(D b) const {return {x+b.x,y+b.y,z+b.z};}
    D operator-(D b) const {return {x-b.x,y-b.y,z-b.z};}
    D operator*(double k) const {return {x*k,y*k,z*k};}
    double dot(D b) const {return x*b.x+y*b.y+z*b.z;}
    D cross(D b) const {return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
    double len() const {return std::sqrt(dot(*this));}
};
struct Tri {int a,b,c;};
struct Frame {
    int a,b,c;
    D normal;
    double h,g,k;
    Frame(Tri f,const D *x):a(f.a),b(f.b),c(f.c) {
        D e=x[b]-x[a],d=x[c]-x[a],n=e.cross(d);
        h=1/e.len(); g=d.dot(e)*h*h; k=1/(n.len()*h); normal=n*(1/n.len());
    }
    double project(D *p,const double *mass,double lo=.391,double hi=1.738,double area=.281,double dot=.11) const {
        D d=p[b]-p[a], e=p[c]-p[a], u=d*h, v=(e-d*g)*k;
        double xx=u.dot(u), xy=u.dot(v), yy=v.dot(v);
        D n=u.cross(v);
        double sum=xx+yy, det=n.dot(n), z=n.dot(normal);
        // Reject no healthy element. The two polynomial tests bound both
        // eigenvalues of the metric without a square root.
        if(sum>=2*lo*lo && sum<=2*hi*hi && det>=area*area && z>0 && z*z>=dot*dot*det
           && (det+(lo*lo-sum)*lo*lo)>=0 && (det+(hi*hi-sum)*hi*hi)>=0)return 0;
        double worst=0;
        auto move=[&](D s,D t,double loss){
            D C=t*k,B=s*h-C*g,A=(B+C)*-1;
            double den=(mass[a]+.005)*A.dot(A)+(mass[b]+.005)*B.dot(B)+(mass[c]+.005)*C.dot(C);
            if(den<1e-22)return;
            double step=.78*loss/den;
            double bound=.18/std::sqrt(den);
            step=std::clamp(step,-bound,bound);
            p[a]=p[a]+A*(mass[a]*step); p[b]=p[b]+B*(mass[b]*step); p[c]=p[c]+C*(mass[c]*step);
            worst=std::max(worst,std::abs(loss));
        };
        double norm=std::sqrt(det);
        if(z<dot*norm) {
            // Derivative of the signed oriented area of the tangent pair.
            D r=normal;
            if(norm>1.e-9)r=r-n*(dot/norm);
            move(v.cross(r),r.cross(u),std::max(.004,dot*norm-z));
            if(z<0)return worst;
        }
        double disc=std::sqrt(std::max(0.,sum*sum-4*det));
        double L=std::sqrt(.5*(sum+disc));
        double l=norm/std::max(L,1e-14);
        if(l<lo || L>hi){
            double theta=.5*std::atan2(2*xy,xx-yy);
            double c1=std::cos(theta),s1=std::sin(theta);
            if(L>hi) {
                D q=(u*c1+v*s1)*(1/L);
                move(q*c1,q*s1,hi-L);
            }
            if(l<lo && l>1.e-12) {
                D q=(v*c1-u*s1)*(1/l);
                move(q*(-s1),q*c1,lo-l);
            }
        }
        // A principal direction can approach its bound asymptotically.
        // Track the area loss independently even on the last such step.
        if(norm<area)worst=std::max(worst,area-norm);
        if(norm<area && norm>1e-10 && l>=lo-.0005 && L<=hi+.0005) {
            D r=n*(1/norm);
            move(v.cross(r),r.cross(u),area-norm);
        }
        return worst;
    }
};
extern "C" double correct(const D *x,D *p,const Tri *t,int nf,const double *mass,int steps,
                          const Tri *pairs, const double *mix,int np,const D *spheres,int ns) {
    std::vector<Frame> frames;
    frames.reserve(nf);
    std::vector<int> near;
    for(int i=0;i<nf;++i){
        frames.emplace_back(t[i],x);
        for(int j=0;j<ns;++j)
            for(int q:{t[i].a,t[i].b,t[i].c})
                if((x[q]-spheres[j]).len()<21)near.push_back(q*ns+j);
    }
    std::sort(near.begin(),near.end());
    near.erase(std::unique(near.begin(),near.end()),near.end());
    double delta=0;
    for(int step=0;step<steps;++step){
        delta=0;
        for(int i=0;i<nf;++i)delta=std::max(delta,frames[step%2==0?i:nf-i-1].project(p,mass));
        for(int ix:near){
            int i=ix/ns,j=ix%ns;
            D d=p[i]-spheres[j];
            double r=d.len();
            if(r<12.54 && r>0 && mass[i]>0) p[i]=spheres[j]+d*(12.54/r);
        }
        for(int i=0;i<np;++i) {
            int a=pairs[i].a,b=pairs[i].b,c=pairs[i].c;
            double l=mix[i],r=1.-l;
            double w=mass[a]+mass[b]*l*l+mass[c]*r*r;
            if(w<=0)continue;
            D e=(p[b]*l+p[c]*r-p[a]);
            delta=std::max(delta,e.len());
            p[a]=p[a]+e*(mass[a]/w);
            p[b]=p[b]-e*(l*mass[b]/w);
            p[c]=p[c]-e*(r*mass[c]/w);
        }
        if(delta<.0004)break;
    }
    return delta;
}

// Project neighboring keys together. At a sub-tick the derivative with
// respect to either key is the spatial derivative times its time weight.
// Only active temporal intervals are iterated. Rigid motion is unaffected.
struct Interval {
    Frame element;
    int start;
    double sample(D *x,D *y,const double *mx,const double *my,double b,bool apply) const {
        double a=1-b;
        int idx[3]={element.a,element.b,element.c};
        D corner[3],before[3];
        double m[3];
        for(int i=0;i<3;++i){
            int j=idx[i];
            before[i]=corner[i]=x[j]*a+y[j]*b;
            m[i]=mx[j]*a*a+my[j]*b*b;
        }
        Frame local=element;
        local.a=0;local.b=1;local.c=2;
        double loss=local.project(corner,m,.381,1.769,.270,.067);
        if(apply && loss>0){
            for(int i=0;i<3;++i)if(m[i]>0){
                int j=idx[i];
                D delta=(corner[i]-before[i])*(1/m[i]);
                x[j]=x[j]+delta*(mx[j]*a);
                y[j]=y[j]+delta*(my[j]*b);
            }
        }
        return loss;
    }
    double pass(D *p,const double *mass,int nv,bool apply) const {
        D *x=p+nv*start;
        const double *mx=mass+nv*start;
        double worst=0.;
        for(double k:{.25,.75,.5,0.,1.})
            worst=std::max(worst,sample(x,x+nv,mx,mx+nv,k,apply));
        return worst;
    }
};

extern "C" int interleave(const D *x,D *p,const Tri *t,int nf,int nv,int keys,const double *mass,int steps) {
    std::vector<Frame> faces;
    for(int f=0;f<nf;++f)faces.emplace_back(t[f],x);
    std::vector<Interval> list;
    std::vector<unsigned char> changed(nv*keys),seen(nv*keys);
    int count=0;
    for(int wave=0;wave<12;++wave){
        list.clear();
        std::fill(seen.begin(),seen.end(),0);
        for(int i=0;i<keys-1;++i){
            int a=nv*i;
            D *v=p+a,*w=v+nv;
            for(const auto &q:faces){
                bool moved=false;
                for(int k:{q.a,q.b,q.c}) {
                    if(wave==0){
                        D d=v[k]-w[k];
                        moved|=d.dot(d)>1.e-14;
                    }else moved|=changed[a+k]||changed[a+nv+k];
                }
                if(!moved)continue;
                Interval pair{q,i};
                if(pair.pass(p,mass,nv,false)>.0005){
                    list.push_back(pair);
                    for(int k:{q.a,q.b,q.c})seen[a+k]=seen[a+nv+k]=1;
                }
            }
        }
        if(list.empty())break;
        if(wave==0)count=int(list.size());
        changed.swap(seen);
        // Include incident triangles around each active point. This lets
        // the repair redistribute strain without creating a new fold.
        list.clear();
        for(int i=0;i<keys-1;++i){
            int a=nv*i;
            for(const auto &q:faces){
                bool affected=false;
                for(int k:{q.a,q.b,q.c})
                    affected|=changed[a+k]||changed[a+nv+k];
                if(affected){
                    list.push_back({q,i});
                    for(int k:{q.a,q.b,q.c})seen[a+k]=seen[a+nv+k]=1;
                }
            }
        }
        changed.swap(seen);
        for(int j=0;j<steps;++j){
            double worst=0.;
            for(int i=0;i<int(list.size());++i)
                worst=std::max(worst,list[j%2==0?i:list.size()-1-i].pass(p,mass,nv,true));
            if(worst<.0002)break;
        }
    }
    return count;
}
