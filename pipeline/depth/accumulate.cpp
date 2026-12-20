// Find a common depth along each incoming ray, under all accepted cameras.
// This is a proposal search. The final gate works on actual triangles.
#include <cstdint>
#include <cmath>
#include <limits>
#include <algorithm>
namespace {
struct Ray {
    double x,y,z,d;
};
inline Ray at(const Ray& r, double k, const Ray& s){
    return {r.x+k*s.x,r.y+k*s.y,r.z+k*s.z,r.d+k*s.d};
}
inline Ray project(const double* m, double x,double y,double z, double h){
    Ray p;
    p.x=m[0]*x+m[1]*y+m[2]*z+m[3]*h;
    p.y=m[4]*x+m[5]*y+m[6]*z+m[7]*h;
    p.z=m[8]*x+m[9]*y+m[10]*z+m[11]*h;
    p.d=m[12]*x+m[13]*y+m[14]*z+m[15]*h;
    return p;
}
}
extern "C" int cap_rays(int count,int views,const double* matrices,const std::int32_t* sizes,
                    const float*const* depth,const float* xyz,const float* slopes,
                    const float* ends,float step,int iterations,float* result){
    if (views>16 || views<=0 || !(step>0.) || iterations<0) return 1;
    for(int i=0;i<count;++i){
        Ray base[16],delta[16];
        const float* p=xyz+3*i;
        const float* v=slopes+3*i;
        for(int j=0;j<views;++j){
            base[j]=project(matrices+16*j,p[0],p[1],p[2],1.);
            delta[j]=project(matrices+16*j,v[0],v[1],v[2],0.);
        }
        auto feasible=[&](double k){
            for(int j=0;j<views;++j){
                const Ray u=at(base[j],k,delta[j]);
                if (!(u.d>1e-8)) return false;
                const double x=u.x/u.d, y=u.y/u.d;
                const int w=sizes[2*j], h=sizes[2*j+1];
                if (!(x>=0. && y>=0. && x<w-1 && y<h-1)) return false;
                const int l=int(x),t=int(y);
                const float* b=depth[j]+l+t*w;
                const double fx=x-l,fy=y-t;
                const double d=(1.-fy)*((1.-fx)*b[0]+fx*b[1])+fy*((1.-fx)*b[w]+fx*b[w+1]);
                if (!(u.z<d)) return false;
            }
            return true;
        };
        double start=ends[2*i],end=ends[2*i+1];
        result[i]=std::numeric_limits<float>::quiet_NaN();
        if(!(start<=end))continue;
        if(feasible(0.) && start<=0.&&end>=0.){
            result[i]=0;continue;
        }
        double center=std::max(start,std::min(0.,end));
        if(feasible(center)){result[i]=float(center);continue;}
        double width=std::max(center-start,end-center);
        bool done=false;
        for(double dist=step;dist<width+step&&!done;dist+=step){
            for(int sign: {-1,1}){
                double k=std::max(start,std::min(center+sign*dist,end));
                if(k==center||(dist-step>=std::abs(k-center))||!feasible(k))continue;
                double miss=center+sign*(dist-step),ok=k;
                for(int r=0;r<iterations;++r){
                    double mid=.5*(miss+ok);
                    if(feasible(mid))ok=mid;else miss=mid;
                }
                result[i]=float(ok);
                done=true;
                break;
            }
        }
    }
    return 0;
}


// Signed distance from an incoming ray to joint support. Nearest-surface
// extension makes the field continuous just beyond the old silhouette.
// This guides camera optimisation only. Actual visibility is still checked
// on the undisplaced, full-resolution depth buffers and triangles.
extern "C" int ray_clearance(int count, int views, const double* matrices,
                            const std::int32_t* sizes, const float*const* depth,
                            const float*const* silhouette, const double* xyz,
                            const double* slopes, double step, int iterations,
                            double* result) {
    if (views > 16 || views <= 0 || !(step > 0.) || iterations < 1) return 1;
    for (int i = 0; i < count; ++i) {
        Ray base[16], delta[16];
        const double* p = xyz + 3*i;
        const double* v = slopes + 3*i;
        for (int j = 0; j < views; ++j) {
            base[j] = project(matrices + 16*j, p[0], p[1], p[2], 1.);
            delta[j] = project(matrices + 16*j, v[0], v[1], v[2], 0.);
        }
        auto evaluate = [&](double k, double best) {
            double nearest = 1.e6;
            for (int j = 0; j < views; ++j) {
                const Ray u = at(base[j], k, delta[j]);
                if (!(u.d > 1e-8)) return -1.e6;
                const double x = u.x / u.d, y = u.y / u.d;
                const int w = sizes[2*j], h = sizes[2*j+1];
                if (!(x >= 0. && y >= 0. && x < w-1 && y < h-1)) return -1.e6;
                const int l = int(x), t = int(y);
                const double fx = x-l, fy = y-t;
                auto read = [&](const float* a) {
                    const float* b = a + t*w + l;
                    return (1.-fy)*((1.-fx)*b[0]+fx*b[1])+fy*((1.-fx)*b[w]+fx*b[w+1]);
                };
                nearest = std::min(nearest, read(silhouette[j]));
                if (nearest <= best) break;
                nearest = std::min(nearest, .65 * (read(depth[j])-u.z));
                if (nearest <= best) break;
            }
            return nearest;
        };
        // Positive clearance is sufficient. Negative clearance supplies a
        // gradient instead of a binary rejection when a camera needs to move.
        double best = evaluate(0., -1.e6), location = 0.;
        for (int t = 1; t <= iterations && best < step; ++t) {
            for (int sign: {-1,1}) {
                const double k = sign * step * t;
                const double here = evaluate(k, best);
                if (here > best) { best = here; location = k; }
            }
        }
        double half = step;
        for (int t = 0; t < 3 && best < step; ++t) {
            half *= .5;
            for (int sign: {-1, 1}) {
                const double k = location + sign * half;
                if (std::abs(k) > iterations * step) continue;
                const double here = evaluate(k, best);
                if (here > best) { best = here; location = k; }
            }
        }
        result[i] = best;
    }
    return 0;
}
