// Deterministic two-pass orthographic clay for the actual evaluated triangles.
// Positions are millimetres. Positive camera depth points towards the observer.
#include <algorithm>
#include <cmath>
#include <vector>
#include <stdint.h>
using std::vector;
struct Vec {
    float x,y,z;
    Vec operator+(Vec q) const {return {x+q.x,y+q.y,z+q.z};}
    Vec operator-(Vec q) const {return {x-q.x,y-q.y,z-q.z};}
    Vec operator*(float f) const {return {x*f,y*f,z*f};}
    float dot(Vec b) const {return x*b.x+y*b.y+z*b.z;}
    Vec cross(Vec b) const {return {y*b.z-b.y*z,z*b.x-b.z*x,x*b.y-b.x*y};}
    Vec unit() const {return *this*(1.f/sqrtf(std::max(1.e-25f,dot(*this))));}
};
struct Tri {int a,b,c;};
struct Fragment {int face; float b,c;};
struct Map {
    int w,h;
    float px;
    Vec right,up,eye;
    vector<float> z;
    Map(int w,int h,float px,Vec right, Vec up,Vec eye):
        w(w),h(h),px(px),right(right),up(up),eye(eye),z(w*h,-1.e6f){}
    Vec project(Vec p) const {
        return {p.dot(right)*px+.5f*(w-1),.5f*(h-1)-p.dot(up)*px,p.dot(eye)};
    }
    void draw(const Vec *v, int nv, const Tri *t, int nf, Fragment *hits) {
        vector<Vec> screen(nv);
        for(int i=0;i<nv;++i) screen[i]=project(v[i]);
        for(int i=0;i<nf;++i) {
            Vec a=screen[t[i].a], b=screen[t[i].b], c=screen[t[i].c];
            int x0=std::max(0,(int)ceilf(std::min({a.x,b.x,c.x})));
            int x1=std::min(w-1,(int)floorf(std::max({a.x,b.x,c.x})));
            int y0=std::max(0,(int)ceilf(std::min({a.y,b.y,c.y})));
            int y1=std::min(h-1,(int)floorf(std::max({a.y,b.y,c.y})));
            if(x0>x1 || y0>y1) continue;
            Vec u=b-a, r=c-a;
            float det=u.x*r.y-u.y*r.x;
            if(fabsf(det)<1.e-10f) continue;
            float inv=1.f/det;
            for(int y=y0;y<=y1;++y) for(int x=x0;x<=x1;++x) {
                float m=((x-a.x)*r.y-(y-a.y)*r.x)*inv;
                float n=((y-a.y)*u.x-(x-a.x)*u.y)*inv;
                if(m<-.00001f || n<-.00001f || m+n>1.00001f) continue;
                float d=a.z+m*u.z+n*r.z;
                int j=y*w+x;
                if(d>z[j]) {
                    z[j]=d;
                    if(hits) hits[j]={i,m,n};
                }
            }
        }
    }
};
static float sat(float x){return std::max(0.f,std::min(1.f,x));}
// A material corner contributes its angle, independent of how many
// triangles share it. This avoids striping along a run of split lip quads.
static vector<Vec> angle_normals(const Vec *v,int nv,const Tri *t,int nf){
    vector<Vec> out(nv);
    for(int f=0;f<nf;++f){
        int a=t[f].a,b=t[f].b,c=t[f].c;
        Vec g=(v[b]-v[a]).cross(v[c]-v[a]);
        float s=sqrtf(g.dot(g));
        Vec n=g.unit();
        out[a]=out[a]+n*atan2f(s,(v[b]-v[a]).dot(v[c]-v[a]));
        out[b]=out[b]+n*atan2f(s,(v[c]-v[b]).dot(v[a]-v[b]));
        out[c]=out[c]+n*atan2f(s,(v[a]-v[c]).dot(v[b]-v[c]));
    }
    for(Vec &n:out)n=n.unit();
    return out;
}
// Integrate incident diffuse visibility over the sphere on the deformed mesh.
// In particular a visible tongue gets very little light from behind the cheek.
extern "C" void ambient(const Vec *v,int nv,const Tri *t,int nf,int samples,float *result){
    vector<Vec> n=angle_normals(v,nv,t,nf);
    vector<float> weight(nv);
    for(int i=0;i<nv;++i)result[i]=0;
    int size=640;
    for(int k=0;k<samples;++k){
        float z=1-2*(k+.5f)/samples;
        float phi=2.39996323f*k,r=sqrtf(1-z*z);
        Vec eye={r*cosf(phi),r*sinf(phi),z};
        Vec a=(Vec{0,0,1}).cross(eye).unit();
        Map map(size,size,size/365.f,a,eye.cross(a),eye);
        map.draw(v,nv,t,nf,nullptr);
        for(int i=0;i<nv;++i){
            float w=n[i].dot(eye);
            if(w<=0)continue;
            Vec p=map.project(v[i]+n[i]*.48f);
            int x=int(p.x+.5f),y=int(p.y+.5f);
            if(x<0||y<0||x>=size||y>=size)continue;
            weight[i]+=w;
            float dz=map.z[y*size+x]-p.z;
            result[i]+=w*sat(1.f-dz/1.5f);
        }
    }
    for(int i=0;i<nv;++i)result[i]=weight[i]>.0001f?.025f+.975f*result[i]/weight[i]:1.f;
}
extern "C" void draw(const Vec *v,int nv,const Tri *t,int nf,const float *gray,const Vec *axes,
                     int w,int h,float px,int samples,uint8_t *pixels,int *ids, float *depth) {
    Vec right=axes[0],up=axes[1],eye=axes[2],light=axes[3];
    Map scene(w,h,px,right,up,eye);
    vector<Fragment> hits(w*h);
    scene.draw(v,nv,t,nf,hits.data());
    vector<Vec> normals=angle_normals(v,nv,t,nf);
    int s=std::clamp(std::max(w,h)*2,512,2048);
    Vec axis=up.cross(light).unit();
    Map shadow(s,s,float(s)/(std::max(w,h)/px+80.f),axis,light.cross(axis),light);
    shadow.draw(v,nv,t,nf,nullptr);
    Vec rim=(eye*(-.45f)+right*.84f+up*.37f).unit();
    Vec half=(light+eye).unit();
    struct Offset {int x,y;};
    vector<Offset> taps(samples);
    for(int k=0;k<samples;++k) {
        float phase=2.39996f*k, d=.65f+px*(.35f+13.f*(k+.5f)*(k+.5f)/(samples*samples));
        taps[k]={(int)roundf(cosf(phase)*d),(int)roundf(sinf(phase)*d)};
    }
    for(int y=0;y<h;++y) for(int x=0;x<w;++x) {
        int j=y*w+x; float z=scene.z[j]; depth[j]=z;
        if(z < -1.e5f) {ids[j]=-1; pixels[j]=0;continue;}
        Fragment hit=hits[j]; int i=hit.face; ids[j]=i;
        int a=t[i].a,b=t[i].b,c=t[i].c;
        float wb=hit.b,wc=hit.c,wa=1-wb-wc;
        Vec n=(normals[a]*wa+normals[b]*wb+normals[c]*wc).unit();
        if(n.dot(eye)<-.1f)n=n*(-1);
        Vec p=v[a]*wa+v[b]*wb+v[c]*wc;
        Vec sp=shadow.project(p+n*(.11f+.58f/shadow.px));
        int sx=(int)roundf(sp.x),sy=(int)roundf(sp.y);
        float shade=1;
        if(sx>=2 && sy>=2 && sx<s-2 && sy<s-2) {
            shade=0;
            float bias=.23f+.45f/shadow.px;
            for(int dy=-2;dy<=2;++dy) for(int dx=-2;dx<=2;++dx)
                shade+=sat(.5f+(sp.z+bias-shadow.z[(sy+dy)*s+sx+dx])*.9f)*.04f;
        }
        // Screen-space horizon sampled around each surface tangent.
        float occ=0;
        float nx=n.dot(right),ny=-n.dot(up),nz=n.dot(eye);
        for(auto tap:taps){
            int xx=x+tap.x,yy=y+tap.y;
            if(xx<0||yy<0||xx>=w||yy>=h) continue;
            float dz=scene.z[yy*w+xx]-z;
            if(fabsf(dz)>35) continue;
            float dx=tap.x/px,dy=tap.y/px;
            float r=sqrtf(dx*dx+dy*dy+dz*dz+.01f);
            occ+=sat((dx*nx+dy*ny+dz*nz)/r-.05f)*sat(1-r/34);
        }
        float ao=1-.89f*sat(2.4f*occ/samples);
        auto channel=[&](int k){return wa*gray[4*a+k]+wb*gray[4*b+k]+wc*gray[4*c+k];};
        float base=channel(0);
        float optic=1;
        if(channel(2)<-2.f) {
            float radius=hypotf(channel(1),channel(3));
            optic=.032f+.285f*sat((radius-1.93f)/.22f)-.166f*sat((radius-5.06f)/.33f)
                 +.849f*sat((radius-5.52f)/.36f);
        }
        float f=sat((n.dot(light)+.13f)/1.13f);
        // A broad near-camera bounce lets a viewer follow the tongue in
        // shadow. It is the same on tooth, tissue and outer head.
        float fill=.042f*(.36f+.64f*ao)*(.5f+.5f*sat(n.dot(eye)));
        float value=optic*(fill+base*(ao*(.079f+.042f*n.dot(up)+.085f*sat(n.dot(eye)))
                    + f*(.12f+.88f*shade)*.64f + .26f*sat(n.dot(rim))*ao));
        value+=.074f*powf(sat(n.dot(half)),24)*shade;
        pixels[j]=(uint8_t)std::clamp(242.f*sqrtf(sat(value)),2.f,252.f);
    }
}
