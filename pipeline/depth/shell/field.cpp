// Project a metric voxel to the exact calibrated lens of each working map.
// Positive values are outside. The union of empty spaces should not be
// determined by a single outlying crop, so keep two independent outlines.
#include <algorithm>
#include <cmath>
#include <thread>
#include <vector>

namespace {
inline float sat(float x){ return std::clamp(x, 0.f, 1.f); }
inline float mix(float a,float b,float q){ return a+q*(b-a); }
struct Sensor {
    const float *matrix;
    const float *map;
    int width, height;
    float gain;
    bool outline;
    float pitch;
};
struct Accumulator {
    float a, b, weight, sum;
    void vote(const Sensor &s, float x, float y, float z, float den, float band){
        if(den<1.e-6f) return;
        const float u=x/den, v=y/den;
        const float f=std::clamp(u,0.f,float(s.width-1));
        const float g=std::clamp(v,0.f,float(s.height-1));
        const int i=std::min(int(f),s.width-2), j=std::min(int(g),s.height-2);
        const float *p=s.map+4*(j*s.width+i),*q=p+4*s.width;
        auto at=[&](int k){
            return mix(mix(p[k],p[k+4],f-i),mix(q[k],q[k+4],f-i),g-j);
        };
        // Pixels beyond a crop contain no silhouette evidence. Continue
        // up to the nearest supported sample if the mask touches the rim.
        float outline=at(0)*den;
        const float off=std::abs(f-u)+std::abs(g-v);
        if(s.outline){
            if(outline>0) outline+=off*den*s.pitch;
            if(outline>a){b=a;a=outline;} else if(outline>b){b=outline;}
        }
        if(outline>=0.f || off>0.f)return;
        float dz=z-at(1);
        // Truncate occluded votes. The foreground of another camera may be
        // many centimetres in front of this voxel.
        if(dz< -2.f*band) return;
        float c=std::max(.08f,at(2));
        float trust=at(3) * sat(-outline/(.5f*band));
        float along=std::clamp(c*dz,-band,band);
        float w=s.gain*trust*c*c*sat((dz+2.f*band)/band);
        // Smooth robust likelihood keeps inconsistent noses, ears and
        // cropped borders from voting with unbounded leverage.
        float r=dz/band;
        w/=1.f+.65f*r*r;
        sum+=w*along;
        weight+=w;
    }
};
}

extern "C" void integrate(int nx, int ny, int nz, int count, int jobs,
                          const float *lens,const float *const *images,
                          const int *size,const float *weights,const float *box,float *field){
    std::vector<Sensor> cameras;
    for(int k=0;k<count;++k){
        const auto m=lens+16*k;
        const float pitch=1.f/std::sqrt(m[0]*m[0]+m[1]*m[1]+m[2]*m[2]);
        cameras.push_back({m,images[k],size[2*k],size[2*k+1],weights[2*k],
                           weights[2*k+1]!=0,pitch});
    }
    const float step=box[3], band=box[4], slack=box[5];
    auto worker=[&](int thread){
        std::vector<Accumulator> row(nz);
        for(int i=thread;i<nx;i+=jobs){
            const float x=box[0]+i*step;
            for(int j=0;j<ny;++j){
                const float y=box[1]+j*step;
                std::fill(row.begin(),row.end(),Accumulator{-2.f*band,-2.f*band,0.f,0.f});
                for(auto& c:cameras){
                    float base[4],delta[4];
                    for(int axis=0;axis<4;++axis){
                        const auto m=c.matrix+axis*4;
                        base[axis]=m[0]*x+m[1]*y+m[2]*box[2]+m[3];
                        delta[axis]=step*m[2];
                    }
                    for(int k=0;k<nz;++k){
                        row[k].vote(c,base[0]+k*delta[0],base[1]+k*delta[1],
                                    base[2]+k*delta[2],base[3]+k*delta[3],band);
                    }
                }
                for(int k=0;k<nz;++k){
                    auto &v=row[k];
                    // If several silhouettes reject a voxel, privilege that
                    // width evidence over unreliable extrapolated range.
                    float limit=std::max(v.a-slack,.5f*(v.a+v.b));
                    float prior=std::clamp(limit,-band,band);
                    float value=(v.sum+.025f*prior)/(v.weight+.025f);
                    field[(i*ny+j)*nz+k]=std::max(limit,value);
                }
            }
        }
    };
    std::vector<std::thread> active;
    for(int i=1;i<jobs;++i)active.emplace_back(worker,i);
    worker(0);
    for(auto &t:active)t.join();
}

