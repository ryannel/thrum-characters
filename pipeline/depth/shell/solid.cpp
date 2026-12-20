// Integrate oriented triangle crossings along the third axis. Half-open
// top/left edges count a shared edge once. Depth is accumulated to fractional
// voxel precision. Overlapping positive volumes contribute only once.
#include <algorithm>
#include <cmath>
#include <vector>

struct Point { double x,y,z; };
static double edge(const Point &a,const Point &b,double x,double y){
    // Reverse the edge with exactly opposite arithmetic on the two faces.
    // Fused multiply-subtract otherwise rounds only one of the products.
    volatile double u=(a.x-x)*(b.y-y);
    volatile double v=(a.y-y)*(b.x-x);
    return u-v;
}
static bool accepts(const Point &a,const Point &b,double val){
    if(val!=0.)return val>0.;
    return a.y<b.y || (a.y==b.y && a.x>b.x);
}
struct Cut { double h; int delta; };
extern "C" int solid(const Point *vertices,const int *faces,int count,int nx,int ny,int nz,
                    double sx,double sy,float *out){
    std::vector<std::vector<Cut>> rows(nx*ny);
    for(int f=0;f<count;f++){
        Point a=vertices[faces[3*f]],b=vertices[faces[3*f+1]],c=vertices[faces[3*f+2]];
        double d=edge(a,b,c.x,c.y);
        if(std::abs(d)<1.e-13) continue;
        int change=d<0.?1:-1;
        if(d<0.){std::swap(b,c); d=-d;}
        int left=std::max(0,(int)std::ceil(std::min({a.x,b.x,c.x})-sx));
        int right=std::min(nx-1,(int)std::floor(std::max({a.x,b.x,c.x})-sx));
        int low=std::max(0,(int)std::ceil(std::min({a.y,b.y,c.y})-sy));
        int high=std::min(ny-1,(int)std::floor(std::max({a.y,b.y,c.y})-sy));
        for(int i=left;i<=right;i++)for(int j=low;j<=high;j++){
            double x=i+sx,y=j+sy;
            double u=edge(b,c,x,y),v=edge(c,a,x,y),w=edge(a,b,x,y);
            if(!accepts(b,c,u)||!accepts(c,a,v)||!accepts(a,b,w))continue;
            double h=(a.z*u+b.z*v+c.z*w)/d;
            rows[i*ny+j].push_back({h,change});
        }
    }
    int open=0;
    for(int k=0;k<nx*ny;k++){
        auto &r=rows[k];
        if(!r.size())continue;
        std::sort(r.begin(),r.end(),[](Cut a,Cut b){return a.h<b.h;});
        int winding=0;
        double start=0.;
        for(auto c:r){
            if(winding==0)start=c.h;
            winding+=c.delta;
            if(winding!=0)continue;
            int lo=std::max(0,(int)std::floor(start+.5));
            int hi=std::min(nz-1,(int)std::floor(c.h+.5));
            for(int j=lo;j<=hi;j++){
                out[k*nz+j]+=float(std::max(0.,std::min(c.h,j+.5)-std::max(start,j-.5)));
            }
        }
        open+=winding!=0;
    }
    return open;
}
