// Ordered correspondences of two orthographic range lines. A sample can
// be shared, visible only in A, or visible only in B. Gaps are explicit.
// The two depth priors are expressed as predicted coordinates on the
// opposite sensor, in the same sampling units as the alignment grid.
#include <vector>
#include <algorithm>
#include <cmath>

struct Sample {
    float x,y,z;
    float first,second,expected;
};
static inline float sq(float x) {return x*x;}
static inline float robust(float x){return x/(1.f+x*.20f);}
static inline float hidden(float facing,float distance,float cost){
    float p=std::min(1.f,std::max(0.f,facing*2.f));
    return cost*(.15f+.85f*p) + .040f*robust(sq(std::max(0.f,distance)));
}

extern "C" float line(int m,int n,const Sample* a,const Sample* b,
                      float scale,float slope,float skip,float open,
                      float* za,float* zb,float* wa,float* wb) {
    constexpr float inf=1.e12f;
    std::vector<float> V((m+1)*(n+1),inf),S(V),U(n+1,inf);
    std::vector<unsigned char> trace(V.size(),0),matched(V.size(),0);
    auto id=[=](int i,int j){return (n+1)*i+j;};
    V[0]=0.f;
    for(int i=1;i<=m;++i){
        auto &s=a[i-1];
        V[id(i,0)]=V[id(i-1,0)]+hidden(s.second,-s.expected*scale,skip);
        float H=inf;
        for(int j=1;j<=n;++j){
            auto &t=b[j-1];
            int k=id(i,j);
            float x=(i-1-t.expected)*scale,y=(j-1-s.expected)*scale;
            float na=(s.first+t.first)*.5f;
            float nb=(s.second+t.second)*.5f;
            float d=sq(s.x-t.x)+sq(s.y-t.y)+sq(s.z-t.z);
            float cost=d/(1.f+1.6f*d)+.012f*(robust(x*x)+robust(y*y))+.0015f*(x*x+y*y);
            float c=slope/(.1f+na*na+nb*nb);
            float best=V[id(i-1,j-1)]+2.f*cost+c*sq(na-nb);
            unsigned char code=5;
            auto step=[&](int p,int q){
                float val=V[id(i-p,j-q)]+(p+q)*cost+2.f*c*sq(q*na-p*nb)/(p+q);
                if(val<best){best=val;code=p*4+q;}
            };
            if(i>=2)step(2,1);
            if(j>=2)step(1,2);
            if(i>=3)step(3,1);
            if(j>=3)step(1,3);
            // Continue or start a gap. At fixed A, any B-only sample
            // must project behind the running maximum of A and vice versa.
            // Gaps need a shared contact between them. The end of an
            // A-only run or the beginning of a B-only run is a point
            // in front of both scans. Charge its transverse discrepancy.
            S[k]=best;matched[k]=code;
            float addA=S[id(i-1,j)]+open;
            float addB=S[id(i,j-1)]+(i==m?0.f:open)+open*.25f*sq(y);
            int flags=(U[j]<addA?16:0)|(H<addB?32:0);
            U[j]=std::min(addA,U[j])+hidden(s.second,y,skip);
            H=std::min(addB,H)+hidden(t.first,-x,skip);
            float endA=U[j]+open*.25f*sq(x);
            if(endA<best){best=endA;code=4;}
            if(H<best){best=H;code=1;}
            V[k]=best;trace[k]=code|flags;
        }
    }
    int i=m,j=n,forced=0;
    while(i&&j){
        int bits=trace[id(i,j)],move=forced==9?matched[id(i,j)]:(forced?forced:bits&15);
        int p=move>>2,q=move&3;
        forced=0;
        if(!p){
            wb[j-1]=0.f;
            zb[j-1]=i-1;
            forced=(bits&32)?1:9;
        }else if(!q){
            wa[i-1]=0.f;
            za[i-1]=j-1;
            forced=(bits&16)?4:9;
        }else{
            for(int k=0;k<p;++k){za[i-k-1]=j-1-float(k*q)/p;wa[i-k-1]=1.f;}
            for(int k=0;k<q;++k){zb[j-k-1]=i-1-float(k*p)/q;wb[j-k-1]=1.f;}
        }
        i-=p;j-=q;
    }
    return V.back();
}

