// Raw dual-grid quads have no guaranteed exterior winding. Assign a consistent
// sign per connected manifold patch. Never merge, move or remove an input vertex.
#include <cstdint>
#include <vector>
#include <numeric>
#include <algorithm>
#include <cmath>

struct Edge { int a,b,id; bool flipped; };
struct Disjoint {
    std::vector<int> parent,rank,sign;
    explicit Disjoint(int n):parent(n),rank(n),sign(n,1) {
        std::iota(parent.begin(),parent.end(),0);
    }
    int find(int i) {
        if (parent[i]==i) return i;
        int previous=parent[i];
        parent[i]=find(previous);
        sign[i]*=sign[previous];
        return parent[i];
    }
    bool join(int a,int b,int relative) {
        int x=find(a),y=find(b);
        int delta=sign[a]*relative*sign[b];
        if (x==y) return delta==1;
        if(rank[x]<rank[y])std::swap(x,y);
        parent[y]=x;sign[y]=delta;
        if(rank[x]==rank[y]) ++rank[x];
        return true;
    }
};

extern "C" int orient(int count, const double* verts, int* faces, int* report, const int* votes) {
    std::vector<Edge> edges;edges.reserve(3ull*count);
    for (int i=0;i<count;++i) {
        for(int j=0;j<3;++j) {
            int a=faces[3*i+j],b=faces[3*i+(j+1)%3];
            edges.push_back({std::min(a,b),std::max(a,b),i,a>b});
        }
    }
    std::sort(edges.begin(),edges.end(),[](const Edge& a,const Edge& b){
        return a.a!=b.a?a.a<b.a:a.b!=b.b?a.b<b.b:a.id<b.id;
    });
    // Orient visible faces first. On a non-orientable sheet conflicting
    // parity constraints should not propagate across the whole forehead.
    Disjoint d(count+1);
    for (int i=0;i<count;++i)
        if (votes[i]!=0)d.join(count,i,votes[i]>0?1:-1);
    int contrary=0,ambiguous=0;
    for (size_t i=0;i<edges.size();) {
        size_t j=i+1;
        while(j<edges.size() && edges[j].a==edges[i].a && edges[j].b==edges[i].b)++j;
        if(j-i==2) {
            auto a=edges[i], b=edges[i+1];
            if (a.flipped==b.flipped)++contrary;
            if (!d.join(a.id,b.id,a.flipped==b.flipped?-1:1))++ambiguous;
        }
        i=j;
    }
    std::vector<double> volume(count);
    int groups=0;
    for(int i=0;i<count;++i) {
        int k=d.find(i);
        groups+=(i==k);
        const double* a=verts+faces[3*i]*3;
        const double* b=verts+faces[3*i+1]*3;
        const double* c=verts+faces[3*i+2]*3;
        double v=0;
        for(int j=0;j<3;++j) {
            int s=(j+1)%3,t=(j+2)%3;
            v+=a[j]*((b[s]-a[s])*(c[t]-a[t])-(b[t]-a[t])*(c[s]-a[s]));
        }
        volume[k]+=v*d.sign[i];
    }
    int exterior=d.find(count);
    volume[exterior]=d.sign[count];
    int changes=0;
    for(int i=0;i<count;++i) {
        if(d.sign[i]*volume[d.parent[i]]<0){
            std::swap(faces[3*i+1],faces[3*i+2]);
            ++changes;
        }
    }
    report[0]=contrary;report[1]=ambiguous;report[2]=groups;report[3]=changes;
    return 0;
}
