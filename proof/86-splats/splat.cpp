// Front-to-back compositing of projected surface Gaussians. Positions in pixels.
#include <cmath>
#include <algorithm>
extern "C" void draw(const float* data, int count, int width, int height, float* rgba){
    for (int i=0;i<count;++i,data+=10) {
        const float u=data[0],v=data[1];
        // C = J J^T plus a low pass pixel footprint.
        const float a=data[2]*data[2]+data[4]*data[4]+.16f;
        const float b=data[2]*data[3]+data[4]*data[5];
        const float c=data[3]*data[3]+data[5]*data[5]+.16f;
        const float det=a*c-b*b;
        if (!(det>0)) continue;
        int x0=std::max(0,int(u-3*std::sqrt(a))),x1=std::min(width-1,int(u+3*std::sqrt(a)));
        int y0=std::max(0,int(v-3*std::sqrt(c))),y1=std::min(height-1,int(v+3*std::sqrt(c)));
        for(int y=y0;y<=y1;++y) for(int x=x0;x<=x1;++x){
            float* dst=rgba+4*(y*width+x);
            if(dst[3]>.997f) continue;
            const float dx=x-u,dy=y-v;
            const float q=(c*dx*dx-2*b*dx*dy+a*dy*dy)/det;
            if(q>9)continue;
            const float alpha=(1-dst[3])*data[9]*std::exp(-.5f*q);
            for(int k=0;k<3;++k)dst[k]+=alpha*data[6+k];
            dst[3]+=alpha;
        }
    }
}
