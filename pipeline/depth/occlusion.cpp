// A regular range image is piecewise planar in screen depth. Intersect
// each submitted triangle with the two half-cells it overlaps. Both
// depths are affine there, so testing all polygon vertices is sufficient.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {
struct Point {
    double x,y,z;
};
template<int axis,int sign>
inline int cut(const Point* in,int m,Point* out,double value=0.) {
    if(!m)return 0;
    auto distance=[&](Point p){
        double u=axis==0?p.x:(axis==1?p.y:p.x-p.y);
        return (u-value)*sign;
    };
    int n=0;
    Point prev=in[m-1];
    double a=distance(prev);
    for(int k=0;k<m;++k){
        const Point b=in[k];
        double d=distance(b);
        if((a<0&&d>0)||(a>0&&d<0)){
            double t=a/(a-d);
            out[n++]={prev.x+t*(b.x-prev.x),prev.y+t*(b.y-prev.y),prev.z+t*(b.z-prev.z)};
        }
        if(d>=0)out[n++]=b;
        prev=b;a=d;
    }
    return n;
}
bool positive(const Point* p,int n){
    for(int i=1;i+1<n;++i){
        double x=p[i].x-p[0].x,y=p[i].y-p[0].y;
        if(std::abs(x*(p[i+1].y-p[0].y)-y*(p[i+1].x-p[0].x))>1.e-13)return true;
    }
    return false;
}

bool blocked(int w,int h,const float* field,const float* a,const float* b,const float* c,double pad){
    const int xl=std::floor(std::min({a[0],b[0],c[0]})),xr=std::ceil(std::max({a[0],b[0],c[0]}));
    const int yt=std::floor(std::min({a[1],b[1],c[1]})),yb=std::ceil(std::max({a[1],b[1],c[1]}));
    if(xl<0||xr>w||yt<0||yb>h)return true;
    for(int y=yt;y<yb;y++)for(int x=xl;x<xr;x++){
        Point p[10],q[10];
        int i=0;
        for(auto v:{a,b,c})p[i++]={double(v[0])-x,double(v[1])-y,v[2]};
        int m=cut<0,1>(p,3,q);
        m=cut<0,-1>(q,m,p,1.);
        m=cut<1,1>(p,m,q);
        m=cut<1,-1>(q,m,p,1.);
        if(m<3)continue;
        for(int j=0;j<2;j++){
            int n=j?cut<2,1>(p,m,q):cut<2,-1>(p,m,q);
            if(!positive(q,n))continue;
            const auto eq=field+6*(y*w+x)+3*j;
            if(!std::isfinite(eq[0]))return true;
            for(int k=0;k<n;++k){
                if(q[k].z+pad>=eq[0]+q[k].x*eq[1]+q[k].y*eq[2])return true;
            }
        }
    }
    return false;
}
}
extern "C" void blocked_faces(int w,int h,int n,const float* field,const float* pos,const int32_t* tri,
                              float padding,uint8_t* result){
    for(int i=0;i<n;++i){
        result[i]=blocked(w,h,field,pos+3*tri[3*i],pos+3*tri[3*i+1],pos+3*tri[3*i+2],padding);
    }
}
extern "C" int prepare_grid(int w,int h,int n,const float* pos,const int32_t* tri,float* field){
    // Each face starts at (x,y) with diagonal to (x+1,y+1).
    for(int i=0;i<n;i++){
        auto a=pos+3*tri[3*i], b=pos+3*tri[3*i+1],c=pos+3*tri[3*i+2];
        int x=a[0],y=a[1];
        if(a[0]!=x||a[1]!=y||x<0||x>=w||y<0||y>=h)return 0;
        bool lower=(b[0]==x&&b[1]==y+1&&c[0]==x+1&&c[1]==y+1);
        bool upper=(b[0]==x+1&&b[1]==y+1&&c[0]==x+1&&c[1]==y);
        if(!lower&&!upper)return 0;
        auto eq=field+6*(y*w+x)+3*int(upper);
        if(std::isfinite(eq[0]))return 0;
        eq[0]=a[2];
        eq[1]=lower?c[2]-b[2]:c[2]-a[2];
        eq[2]=lower?b[2]-a[2]:b[2]-c[2];
    }
    return 1;
}

