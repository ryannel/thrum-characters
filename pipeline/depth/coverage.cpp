// Sample the union of projected triangles on a regular fractional grid.
// The depth winner does not affect whether the ray reached the mesh.
// Bits encode sample sites, so two overlapping layers never count twice.
#include <cstdint>
#include <cmath>
#include <algorithm>
extern "C" void occupancy(int w,int h,int n,int grid,const float* pos,const int* tri,uint16_t* out){
    for(int i=0;i<n;++i){
        auto a=pos+3*tri[3*i],b=pos+3*tri[3*i+1],c=pos+3*tri[3*i+2];
        float x1=b[0]-a[0],x2=c[0]-a[0],y1=b[1]-a[1],y2=c[1]-a[1];
        float det=x1*y2-x2*y1;
        if(std::abs(det)<1.e-10f)continue;
        float offset=(grid-1)*.5f;
        int xl=std::max(0,int(std::ceil(std::min({a[0],b[0],c[0]})*grid+offset)));
        int xr=std::min(w*grid-1,int(std::floor(std::max({a[0],b[0],c[0]})*grid+offset)));
        int yt=std::max(0,int(std::ceil(std::min({a[1],b[1],c[1]})*grid+offset)));
        int yb=std::min(h*grid-1,int(std::floor(std::max({a[1],b[1],c[1]})*grid+offset)));
        for(int y=yt;y<=yb;y++){
            float dy=(y-offset)/grid-a[1];
            for(int x=xl;x<=xr;x++){
                float dx=(x-offset)/grid-a[0];
                float u=(dx*y2-dy*x2)/det,v=(x1*dy-y1*dx)/det;
                if(u<-.00001f||v<-.00001f||u+v>1.00001f)continue;
                out[(y/grid)*w+x/grid]|=uint16_t(1u<<((y%grid)*grid+x%grid));
            }
        }
    }
}
