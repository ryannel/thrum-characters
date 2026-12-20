// Measure the complement of the projected triangle union in each pixel.
// A sub-sample lattice cannot prove that a narrow crack is closed.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
struct Point { double x, y; };
constexpr int capacity=32;
struct Polygon {
    int size;
    Point corners[capacity];
    Polygon(): size(0) {}
    void push(Point p) { corners[size++]=p; }
    double area() const {
        double twice=0.;
        for(int i=1;i+1<size;++i){
            auto a=corners[0], b=corners[i], c=corners[i+1];
            twice+=(b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x);
        }
        return .5*std::abs(twice);
    }
};
using Pieces=std::vector<Polygon>;
inline double side(Point a,Point b,Point c){
    return (b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x);
}
void append(Pieces& pieces,const Polygon& q){
    if(q.size<3||q.area()<=1.e-14)return;
    pieces.emplace_back();
    pieces.back().size=q.size;
    std::copy_n(q.corners,q.size,pieces.back().corners);
}
// Only the portion inside each successive half-plane can be covered.
// The outside pieces are disjoint, even if the submitted faces overlap.
bool subtract(const Polygon& poly,const Point* t,Pieces& output,bool dense){
    const Polygon *current=&poly;
    // A broad bounding box can refer to thousands of sub-pixel faces.
    // Reject separating axes before splitting. In particular, infinite
    // extensions of edges of a disjoint triangle must not cut a piece.
    if(dense){
        for(int k=0;k<3;++k){
            bool separated=true;
            for(int j=0;j<poly.size;++j){
                if(side(t[k],t[(k+1)%3],poly.corners[j])>0){separated=false;break;}
            }
            if(separated){append(output,poly);return true;}
        }
        for(int k=0;k<poly.size;++k){
            auto a=poly.corners[k],b=poly.corners[(k+1)%poly.size];
            if(side(a,b,t[0])<=0 && side(a,b,t[1])<=0 && side(a,b,t[2])<=0
               && (a.x!=b.x || a.y!=b.y)){
                append(output,poly);
                return true;
            }
        }
    }
    const size_t start=output.size();
    Polygon parts[2];
    for(int k=0;k<3;++k){
        if(current->size+2>capacity)return false;
        auto& next=parts[k%2]; next.size=0;
        Polygon other;
        auto a=t[k],b=t[(k+1)%3];
        auto prev=current->corners[current->size-1];
        double d=side(a,b,prev);
        for(int i=0;i<current->size;++i){
            auto p=current->corners[i];
            double e=side(a,b,p);
            if((d<0&&e>0)||(d>0&&e<0)){
                double u=d/(d-e);
                Point cut{prev.x+u*(p.x-prev.x),prev.y+u*(p.y-prev.y)};
                next.push(cut);
                other.push(cut);
            }
            if(e>=0)next.push(p);
            if(e<=0)other.push(p);
            d=e;prev=p;
        }
        append(output,other);
        if(next.size<3||next.area()<=1.e-14){
            // No measurable overlap. Keep the original connected piece.
            if(dense && output.size()>start+1){
                output.resize(start);
                append(output,poly);
            }
            return true;
        }
        current=&next;
    }
    return true;
}
}

extern "C" int remaining(int w,int h,int n,const float* pos,const int32_t* faces,
                          const uint8_t* domain,float* output){
    try{
        std::vector<std::vector<int>> rows(h),cells(w);
        auto bounds=[&](int i,int axis,int limit,auto emit){
            auto index=faces+3*i;
            double a=pos[3*index[0]+axis],b=pos[3*index[1]+axis],c=pos[3*index[2]+axis];
            double lo=std::clamp(std::min({a,b,c})+.5,0.,double(limit));
            double hi=std::clamp(std::max({a,b,c})+.5,0.,double(limit));
            for(int j=int(std::floor(lo));j<int(std::ceil(hi));++j)emit(j);
        };
        for(int i=0;i<n;++i)bounds(i,1,h,[&](int y){rows[y].push_back(i);});
        Pieces uncovered,next;
        Polygon square;
        square.push({-.5,-.5});square.push({.5,-.5});square.push({.5,.5});square.push({-.5,.5});
        for(int y=0;y<h;++y){
            for(auto& c:cells)c.clear();
            for(int i:rows[y])bounds(i,0,w,[&](int x){
                if(domain[y*w+x])cells[x].push_back(i);
            });
            for(int x=0;x<w;++x){
                if(!domain[y*w+x])continue;
                // Preserve witnesses for ordinary pixels. Retry a pathological
                // pixel with disjoint geometry pruned before partitioning.
                auto measure=[&](bool dense) {
                    uncovered.clear();append(uncovered,square);
                    for(int index:cells[x]){
                        Point t[3];
                        for(int j=0;j<3;++j){
                            auto v=pos+3*faces[3*index+j];
                            t[j]={double(v[0])-x,double(v[1])-y};
                        }
                        double det=side(t[0],t[1],t[2]);
                        if(std::abs(det)<1.e-12)continue;
                        if(det<0)std::swap(t[1],t[2]);
                        next.clear();
                        for(const auto& part:uncovered)
                            if(!subtract(part,t,next,dense))return 1;
                        if(next.size()>16384)return 2;
                        uncovered.swap(next);
                        if(uncovered.empty())break;
                    }
                    return 0;
                };
                if(measure(false)){
                    const auto status=measure(true);
                    if(status)return status;
                }
                if(uncovered.empty())continue;
                double total=0.,largest=0.;
                Point witness{0.,0.};
                for(const auto& part:uncovered){
                    auto area=part.area();
                    total+=area;
                    if(area>largest){
                        largest=area;
                        Point p{0.,0.};
                        for(int k=0;k<part.size;++k){
                            p.x+=part.corners[k].x;p.y+=part.corners[k].y;
                        }
                        witness={p.x/part.size,p.y/part.size};
                    }
                }
                auto record=output+3*(y*w+x);
                record[0]=float(total);
                record[1]=float(witness.x);
                record[2]=float(witness.y);
            }
        }
        return 0;
    } catch(...) {return 3;}
}

