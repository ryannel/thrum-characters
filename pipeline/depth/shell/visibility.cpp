// Cosine-weighted sky visibility over the true first blocking triangle.
// Each direction indexes the *vertex rays* in a parallel 2D grid. A triangle
// tests all rays through its bounding cells at their exact subpixel position.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>

namespace {
struct Pt {float x,y,z;};
float dot(Pt a,Pt b){return a.x*b.x+a.y*b.y+a.z*b.z;}
Pt cross(Pt a,Pt b){return {a.y*b.z-b.y*a.z,a.z*b.x-b.z*a.x,a.x*b.y-b.x*a.y};}
Pt operator-(Pt a,Pt b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
struct Grid {
    std::vector<Pt> uv;
    std::vector<float> distance,weight,sum,total;
    std::vector<int> head,next;
    Grid(int n):uv(n),distance(n),weight(n),sum(n),total(n),next(n){}
    void trace(const Pt *points,const int *faces,int count,const Pt *normals,
               int i,int rays,float scale,float radius) {
        const float z=2.f*(i+.5f)/rays-1.f;
        const double a=i*2.39996322972865332;
        const float r=std::sqrt(1.f-z*z), x=std::cos(a), y=std::sin(a);
        Pt d{r*x,r*y,z},u{-y,x,0},v=cross(d,u);
        float lo=1e20f,top=lo,hi=-lo,bottom=-lo;
        for(int k=0;k<int(uv.size());k++){
            Pt p=points[k];
            const float X=dot(p,u)*scale,Y=dot(p,v)*scale;
            uv[k]={X,Y,dot(p,d)};
            lo=std::min(lo,X);hi=std::max(hi,X);
            top=std::min(top,Y);bottom=std::max(bottom,Y);
            weight[k]=dot(normals[k],d);
        }
        const int W=2+int(hi-lo),H=2+int(bottom-top);
        head.assign(W*H,-1);
        for(int k=0;k<int(uv.size());k++){
            auto &p=uv[k];p.x-=lo;p.y-=top;
            if(weight[k]<=0)continue;
            int id=int(p.x)+int(p.y)*W;
            next[k]=head[id];head[id]=k;distance[k]=radius;
        }
        for(int f=0;f<count;f++){
            int A=faces[3*f],B=faces[3*f+1],C=faces[3*f+2];
            Pt a=uv[A],b=uv[B],c=uv[C],ab=b-a,ac=c-a;
            float det=ab.x*ac.y-ab.y*ac.x;
            if(std::abs(det)<1e-10f)continue;
            int xmin=int(std::min({a.x,b.x,c.x})),xmax=int(std::max({a.x,b.x,c.x}));
            int ymin=int(std::min({a.y,b.y,c.y})),ymax=int(std::max({a.y,b.y,c.y}));
            for(int j=ymin;j<=ymax;j++)for(int l=xmin;l<=xmax;l++)
                for(int k=head[j*W+l];k>=0;k=next[k]){
                    if(k==A||k==B||k==C)continue;
                    Pt q=uv[k]-a;
                    float s=(q.x*ac.y-q.y*ac.x)/det;
                    if(s<0||s>1)continue;
                    float t=(ab.x*q.y-ab.y*q.x)/det;
                    if(t<0||s+t>1)continue;
                    float step=s*ab.z+t*ac.z-q.z;
                    if(step>radius*.001f)distance[k]=std::min(distance[k],step);
                }
        }
        for(int k=0;k<int(uv.size());k++)if(weight[k]>0){
            float a=distance[k]/radius;
            sum[k]+=weight[k]*a*a*(3-2*a);
            total[k]+=weight[k];
        }
    }
};
}
extern "C" int visible(const Pt *positions,const int *tri,const Pt *normals,int n,int count,
                       int rays,int jobs,float scale,float radius,float *out){
    if(n<=0||count<=0||jobs<=0||jobs>32||rays<jobs||scale<=0||radius<=0)return 1;
    std::vector<Grid> work;
    for(int k=0;k<jobs;k++)work.emplace_back(n);
    std::vector<std::thread> pool;
    for(int k=0;k<jobs;k++)pool.emplace_back([&,k]{
        for(int i=k;i<rays;i+=jobs)work[k].trace(positions,tri,count,normals,i,rays,scale,radius);
    });
    for(auto &t:pool)t.join();
    for(int j=0;j<n;j++){
        float a=0,b=0;
        for(auto &g:work){a+=g.sum[j];b+=g.total[j];}
        out[j]=b>0?a/b:1.f;
    }
    return 0;
}

