// Intersect a free or bounded orthographic ray with native silhouette cells.
// The summed-area table is used for rejection only. A positive result always
// has one actual point in all masks. A tie the subdivision cannot decide is
// reported separately and never used to certify a conflict.
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <limits>
#include <vector>

namespace {
struct Projection {
    const int32_t *table;
    int w,h;
    double x,y,dx,dy;
    bool intersects(int l,int t,int r,int b) const {
        const auto *top=table+int64_t(t)*(w+1), *bottom=table+int64_t(b)*(w+1);
        return (bottom[r]-bottom[l])>(top[r]-top[l]);
    }
    bool clip(double origin,double slope,int dim,double &lo,double &hi) const {
        // Enclose even points exactly on the outer face of a pixel.
        const double e=1.e-7+1.e-13*std::abs(origin);
        const double a=-.5-e-origin, b=double(dim)-.5+e-origin;
        if(slope==0) return a<=0 && b>=0;
        lo=std::max(lo,(slope>0?a:b)/slope);
        hi=std::min(hi,(slope>0?b:a)/slope);
        return lo<=hi;
    }
    // Return 1 for a positive midpoint, 0 for an empty enclosing box,
    // -1 when subdivision may still find an admissible point.
    int inspect(double mid,double half) const {
        const double u=x+mid*dx+.5, v=y+mid*dy+.5;
        if(!std::isfinite(u)||!std::isfinite(v)) return -1;
        if(u>=0 && u<w && v>=0 && v<h) {
            const int a=int(u), b=int(v);
            if(intersects(a,b,a+1,b+1)) return 1;
        }
        const double e=1.e-7+1.e-13*(std::abs(x)+std::abs(y)+std::abs(mid*dx)+std::abs(mid*dy));
        const double ru=std::abs(dx)*half+e, rv=std::abs(dy)*half+e;
        // Closed interval for rejection. Touching a cell is not a proof of absence.
        if(u+ru<0 || v+rv<0 || u-ru>=w || v-rv>=h) return 0;
        const int l=int(std::max(0.,u-ru)), t=int(std::max(0.,v-rv));
        const int r=1+int(std::min(double(w-1),u+ru));
        const int b=1+int(std::min(double(h-1),v+rv));
        if(!intersects(l,t,r,b)) return 0;
        return -1;
    }
};

int visit(const std::vector<Projection> &rays,double lower,double upper,
          int depth,int &remaining,double &result) {
    if(remaining--<=0) return -1;
    double mid=lower*.5+upper*.5, half=(upper-lower)*.5;
    bool hit=true;
    for(const auto &q:rays) {
        const int state=q.inspect(mid,half);
        if(state==0) return 0;
        if(state<0) hit=false;
    }
    if(hit) { result=mid; return 1; }
    if(depth<=0 || mid<=lower || mid>=upper) return -1;
    int a=visit(rays,mid,upper,depth-1,remaining,result);
    if(a==1) return 1;
    int b=visit(rays,lower,mid,depth-1,remaining,result);
    if(b==1) return 1;
    return a<0 || b<0 ? -1 : 0;
}
} // namespace

extern "C" void intersect_cells(int count,int cameras,int levels,int budget,
    const double *points,const double *limits,const double *coeff,
    const int32_t *size,const int32_t *const *masks,int8_t *state,double *z) {
    std::vector<Projection> rays(cameras);
    for(int j=0;j<cameras;++j) {
        auto &q=rays[j];
        q.table=masks[j];
        q.w=size[2*j]; q.h=size[2*j+1];
        q.dx=coeff[8*j+4]; q.dy=coeff[8*j+5];
    }
    constexpr double infinity=std::numeric_limits<double>::infinity();
    for(int i=0;i<count;++i) {
        const double x=points[2*i], y=points[2*i+1];
        double lo=limits?limits[2*i]:-infinity, hi=limits?limits[2*i+1]:infinity;
        bool possible=true;
        for(int j=0;j<cameras;++j) {
            auto &q=rays[j];
            const double *c=coeff+8*j;
            q.x=x*c[0]+y*c[2]+c[6];
            q.y=x*c[1]+y*c[3]+c[7];
            if(!q.clip(q.x,q.dx,q.w,lo,hi) || !q.clip(q.y,q.dy,q.h,lo,hi)) {
                possible=false; break;
            }
        }
        if(!possible) { state[i]=0; continue; }
        if(!std::isfinite(lo)||!std::isfinite(hi)) { state[i]=-1; continue; }
        int remaining=budget;
        state[i]=int8_t(visit(rays,lo,hi,levels,remaining,z[i]));
    }
}
