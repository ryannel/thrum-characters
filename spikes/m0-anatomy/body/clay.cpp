// Orthographic CPU proof renderer. Rasterizes actual evaluated Blender geometry
// using smooth normals, directional shadow maps and depth-buffer occlusion.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

struct V {
    float x,y,z;
    V operator+(V a) const {return {x+a.x,y+a.y,z+a.z};}
    V operator-(V a) const {return {x-a.x,y-a.y,z-a.z};}
    V operator*(float s) const {return {x*s,y*s,z*s};}
    V cross(V a) const {return {y*a.z-z*a.y,z*a.x-x*a.z,x*a.y-y*a.x};}
    float dot(V a) const {return x*a.x+y*a.y+z*a.z;}
    V unit() const {return (*this) * (1.f/std::sqrt(std::max(1.e-20f,dot(*this))));}
};

static constexpr float empty=-1.e9f;
float clamp(float x) {return std::min(1.f,std::max(0.f,x));}
struct View {
    int w,h;
    V x,y,z,center;
    float scale;
    std::vector<float> depth;
    View(int width,int height,V eye,V up,V origin,float extent) :
        w(width), h(height), z(eye.unit()), center(origin),
        scale(height/extent),depth(w*h,empty) {
        x=up.cross(z).unit();
        y=x.cross(z);
    }
    V project(V a) const {
        V p=(a-center)*scale;
        return {p.dot(x)+w*.5f,p.dot(y)+h*.5f,p.dot(z)};
    }
    V unproject(int j,int i) const {
        return center+(x*(j-w*.5f)+y*(i-h*.5f)+z*depth[i*w+j])*(1.f/scale);
    }
    template<bool main>
    void draw(int nv, const V* v, int nf, const int* tri, const V* normal, const float* pigment,
              V* out_normal=nullptr, float* out_pigment=nullptr) {
        std::vector<V> projected(nv);
        for (int i=0;i<nv;++i) projected[i]=project(v[i]);
        for(int i=0;i<nf;++i) {
            int ia=tri[3*i],ib=tri[3*i+1],ic=tri[3*i+2];
            V a=projected[ia],b=projected[ib],c=projected[ic];
            V u=b-a,vv=c-a;
            float area=u.x*vv.y-u.y*vv.x;
            if(std::abs(area)<1.e-10f) continue;
            const int left=std::max(0,int(std::ceil(std::min({a.x,b.x,c.x}))));
            const int right=std::min(w-1,int(std::floor(std::max({a.x,b.x,c.x}))));
            const int top=std::max(0,int(std::ceil(std::min({a.y,b.y,c.y}))));
            const int bottom=std::min(h-1,int(std::floor(std::max({a.y,b.y,c.y}))));
            for (int y=top;y<=bottom;++y) for(int x=left;x<=right;++x) {
                const float f=((x-a.x)*vv.y-(y-a.y)*vv.x)/area;
                const float g=((y-a.y)*u.x-(x-a.x)*u.y)/area;
                const float h=1.f-f-g;
                if(std::min({f,g,h}) < -1.e-5f) continue;
                float z=a.z+f*u.z+g*vv.z;
                int index=y*w+x;
                if(z<=depth[index]) continue;
                depth[index]=z;
                if constexpr(main) {
                    out_normal[index]=(normal[ia]*h+normal[ib]*f+normal[ic]*g).unit();
                    out_pigment[index]=pigment[ia]*h+pigment[ib]*f+pigment[ic]*g;
                }
            }
        }
    }

    float shadow(V p, float ndotl) const {
        V t=project(p);
        int x=int(t.x+.5f),y=int(t.y+.5f);
        if(x<2||y<2||x>=w-2||y>=h-2) return 1.f;
        float light=0;
        float epsilon=std::min(6.f,1.f/std::max(.03f,ndotl));
        for(int iy=-2;iy<=2;++iy)for(int ix=-2;ix<=2;++ix) {
            float dz=depth[(y+iy)*w+x+ix]-t.z;
            light+=clamp(1.25f-dz/(2.6f*epsilon));
        }
        return light*.04f;
    }
};

extern "C" void drawclay(int nv,const V* v,int nf,const int* tri,const float* mask,
                        int w,int h,const V* center,const V* eye,const V* light,float height,
                        unsigned char* pixels) {
    std::vector<V> normals(nv);
    for (int i=0;i<nf;++i) {
        int a=tri[3*i],b=tri[3*i+1],c=tri[3*i+2];
        V n=(v[b]-v[a]).cross(v[c]-v[a]);
        normals[a]=normals[a]+n; normals[b]=normals[b]+n; normals[c]=normals[c]+n;
    }
    for (V &p:normals) p=p.unit();
    // A matte review garment broadens the shading normal over covered areas
    // only. Silhouettes, joint sites and underlying geometry stay unchanged.
    std::vector<V> filtered(normals);
    for (int pass=0; pass<6; ++pass) {
        std::vector<V> gathered(filtered);
        for (int i=0;i<nf;++i) {
            int a=tri[3*i],b=tri[3*i+1],c=tri[3*i+2];
            if(mask[a]<-.5f && mask[b]<-.5f && mask[c]<-.5f) continue;
            V sum=filtered[a]+filtered[b]+filtered[c];
            gathered[a]=gathered[a]+sum;gathered[b]=gathered[b]+sum;gathered[c]=gathered[c]+sum;
        }
        for(int i=0;i<nv;++i) if(mask[i]>-.5f) filtered[i]=gathered[i].unit();
    }
    for(int i=0;i<nv;++i) {
        const float k=clamp(mask[i]-.65f);
        normals[i]=(normals[i]*(1.f-k)+filtered[i]*k).unit();
    }
    View main(w,h,*eye,{0,1,0},*center,height);
    std::vector<V> ns(w*h);
    std::vector<float> attire(w*h);
    main.draw<true>(nv,v,nf,tri,normals.data(),mask,ns.data(),attire.data());
    V key=light->unit();
    int n=std::clamp(std::max(w,h)*2,512,2048);
    View sun(n,n,key,{0,1,0},*center,std::max(.48f,height*std::max(1.f,w/float(h))*1.28f));
    sun.draw<false>(nv,v,nf,tri,nullptr,nullptr);
    V rim=(main.x*(-std::tanh(3.f*key.dot(main.x)))-main.z*.5f-main.y*.6f).unit();
    V fill=(main.z-main.y*.7f).unit();
    const float r=std::min(main.scale*.067f,.16f*h);
    std::vector<std::array<float,3>> rays;
    for(int k=0;k<32;++k) {
        float step=(k+1)/32.f;
        float a=k*2.399963f;
        int dx=std::round(std::cos(a)*(2+r*step*step));
        int dy=std::round(std::sin(a)*(2+r*step*step));
        rays.push_back({float(dx),float(dy),float(dx*dx+dy*dy)});
    }
    for(int y=0;y<h;y++)for(int x=0;x<w;x++){
        int idx=y*w+x;
        float value=main.depth[idx];
        auto out=pixels+3*idx;
        if(value==empty){
            float grad=std::clamp(1.f-std::hypot((x-w*.5f)/w,(y-h*.4f)/h),0.f,1.f);
            out[0]=27+18*grad;out[1]=31+18*grad;out[2]=36+19*grad;
            continue;
        }
        V nrm=ns[idx];
        V facing={nrm.dot(main.x),nrm.dot(main.y),nrm.dot(main.z)};
        float ao=0;
        for(auto ray:rays) {
            int xx=x+int(ray[0]),yy=y+int(ray[1]);
            if(xx<0||yy<0||xx>=w||yy>=h) continue;
            float dz=main.depth[yy*w+xx]-value;
            float rsq=ray[2]+dz*dz;
            if(rsq>4*r*r) continue;
            float term=(facing.x*ray[0]+facing.y*ray[1]+facing.z*dz)/std::sqrt(rsq);
            ao+=std::max(term-.035f,0.f)*clamp(1.f-rsq/(4*r*r));
        }
        ao=clamp(1.0f-1.6f*ao/float(rays.size()));
        float key_cos=clamp(nrm.dot(key));
        float vis=key_cos>0?sun.shadow(main.unproject(x,y),key_cos):0;
        float shade=.068f+.106f*clamp(nrm.dot(fill))+.058f*(.5f+.5f*nrm.y);
        shade+=.53f*key_cos*vis+.14f*clamp(nrm.dot(rim))*clamp(1.f-facing.z);
        float coverage=clamp(6.f*(attire[idx]-.42f));
        shade*=std::max(.115f,ao)*(1-.55f*coverage);
        unsigned char grey=std::clamp(255.f*std::sqrt(shade),0.f,255.f);
        out[0]=grey;out[1]=grey;out[2]=grey;
    }
}
