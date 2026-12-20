// Test every candidate triangle, including those hidden by other candidates.
// Same pixel centres, inclusion tolerance and depth order as raster.cpp.
#include <cmath>
#include <algorithm>
extern "C" void shadow(int w,int h,int n,const float* pos,const int* tri,
                       const float* depth,const unsigned char* gaps,unsigned char* reject){
    for(int i=0;i<n;++i){
        auto a=pos+3*tri[3*i],b=pos+3*tri[3*i+1],c=pos+3*tri[3*i+2];
        float x1=b[0]-a[0],x2=c[0]-a[0],y1=b[1]-a[1],y2=c[1]-a[1];
        float det=x1*y2-x2*y1;
        if(std::abs(det)<1.e-10f)continue;
        int xl=std::max(0,int(std::ceil(std::min({a[0],b[0],c[0]}))));
        int xr=std::min(w-1,int(std::floor(std::max({a[0],b[0],c[0]}))));
        int yt=std::max(0,int(std::ceil(std::min({a[1],b[1],c[1]}))));
        int yb=std::min(h-1,int(std::floor(std::max({a[1],b[1],c[1]}))));
        for(int y=yt;y<=yb&&!reject[i];++y)for(int x=xl;x<=xr;++x){
            int k=y*w+x;
            if(gaps[k])continue;
            float u=((x-a[0])*y2-(y-a[1])*x2)/det,v=(x1*(y-a[1])-y1*(x-a[0]))/det;
            if(u<-.00001f||v<-.00001f||u+v>1.00001f)continue;
            // Preserve exact vertex depths even when subtracting a distant neighbour.
            float z=u==1.f&&v==0.f?b[2]:(v==1.f&&u==0.f?c[2]:a[2]+u*(b[2]-a[2])+v*(c[2]-a[2]));
            if(z>=depth[k]){reject[i]=1;break;}
        }
    }
}

