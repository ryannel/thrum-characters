// Screened Poisson integration on a regular masked sensor. Input edges are
// incident to the right and down. An absent edge must have zero conductance.
#include <vector>
#include <cmath>
#include <algorithm>
#include <memory>

namespace {
struct Level {
    int w,h,n;
    std::vector<float> x,r,wx,wy,diag;
    std::unique_ptr<Level> child;
    Level(int W,int H):w(W),h(H),n(w*h),x(n),r(n),wx(n),wy(n),diag(n){}
    void prepare(){
        if(std::min(w,h)>5)child.reset(new Level((w+1)/2,(h+1)/2));
        for(int i=0;i<n;++i){
            if(child){
                int j=(i/w/2)*child->w+(i%w/2);
                child->diag[j]+=diag[i];
                if(i%w%2)child->wx[j]+=.5f*wx[i];
                if(i/w%2)child->wy[j]+=.5f*wy[i];
            }
            float d=diag[i]+wx[i]+wy[i]+(i?wx[i-1]:0)+(i>=w?wy[i-w]:0);
            diag[i]=d>1.e-14f?1.f/d:0.f;
        }
        if(child)child->prepare();
    }
    inline float surrounding(int i,const float* u)const{
        return (i?wx[i-1]*u[i-1]:0)+(i>=w?wy[i-w]*u[i-w]:0)+
               (i+1<n?wx[i]*u[i+1]:0)+(i+w<n?wy[i]*u[i+w]:0);
    }
    void smooth(bool reverse){
        // Symmetric red-black sweeps. Each pass reads only the other parity.
        for(int p=0;p<2;++p)
            for(int j=0;j<h;++j)
                for(int i=j*w+((j+p+int(reverse))%2);i<(j+1)*w;i+=2)
                    x[i]=(r[i]+surrounding(i,x.data()))*diag[i];
    }
    void cycle(){
        std::fill(x.begin(),x.end(),0);
        smooth(false);
        if(child){
            auto& c=*child;
            std::fill(c.r.begin(),c.r.end(),0);
            for(int j=0;j<h;++j)for(int k=0;k<w;++k){
                int i=j*w+k;
                if(diag[i])c.r[j/2*c.w+k/2]+=r[i]+surrounding(i,x.data())-x[i]/diag[i];
            }
            c.cycle();
            for(int j=0;j<h;++j)for(int k=0;k<w;++k)
                x[j*w+k]+=c.x[j/2*c.w+k/2];
        }else for(int i=0;i<5;++i){smooth(true);smooth(false);}
        smooth(true);
    }
    void product(const float* u,std::vector<float>& ans){
        for(int i=0;i<n;++i)ans[i]=diag[i]?u[i]/diag[i]-surrounding(i,u):0;
    }
};
}

extern "C" int membrane(int w,int h,int iters,float tol,const float *d,
                        const float* cx,const float* cy,const float* rhs,float *z){
    Level g(w,h);
    int n=w*h;
    std::copy(d,d+n,g.diag.begin());
    std::copy(cx,cx+n,g.wx.begin());
    std::copy(cy,cy+n,g.wy.begin());
    g.prepare();
    std::vector<float> p(n,0),ap(n);
    g.product(z,ap);
    for(int i=0;i<n;++i)g.r[i]=rhs[i]-ap[i];
    double before=0,target=0;
    for(int j=0;j<iters;++j){
        g.cycle();
        double v=0;
        for(int i=0;i<n;++i)v+=double(g.r[i])*g.x[i];
        if(!j)target=v*tol*tol;
        if(v<=target||v<=1.e-20)return j;
        float beta=j?float(v/before):0;
        for(int i=0;i<n;++i)p[i]=g.x[i]+beta*p[i];
        g.product(p.data(),ap);
        double total=0;
        for(int i=0;i<n;++i)total+=double(ap[i])*p[i];
        if(total<=1.e-20)return j;
        float alpha=float(v/total);
        for(int i=0;i<n;++i){
            z[i]+=alpha*p[i];
            g.r[i]-=alpha*ap[i];
        }
        before=v;
    }
    return iters;
}

