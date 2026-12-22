// Independent crossing check for near-coplanar GLB cells. The groom
// test stores two edges in float and divides by a small determinant.
// Test signs in double using all original vertices, in native metres.
// The stronger no-fold guarantee for paired meshes is in h3_closed_order.
#include "../../pipeline/projector.cpp"

namespace {
double side(V a, V b, V c, V d) {
    double x=double(b.x)-a.x, y=double(b.y)-a.y, z=double(b.z)-a.z;
    double u=double(c.x)-a.x, v=double(c.y)-a.y, w=double(c.z)-a.z;
    return (y*w-z*v)*(double(d.x)-a.x)
          +(z*u-x*w)*(double(d.y)-a.y)
          +(x*v-y*u)*(double(d.z)-a.z);
}

bool cuts(V p, V q, const V* v, const int* f) {
    V a=v[f[0]], b=v[f[1]], c=v[f[2]];
    double s=side(a,b,c,p), t=side(a,b,c,q);
    if ((s>0 && t>0) || (s<0 && t<0) || (s==0 && t==0))return false;
    double i=side(p,q,a,b), j=side(p,q,b,c), k=side(p,q,c,a);
    return (i>=0 && j>=0 && k>=0) || (i<=0 && j<=0 && k<=0);
}

bool through(const V* v, const int* f, const int* g) {
    // When just one vertex is shared, any other intersection must pass
    // through an opposite edge. The two incident edges meet at the vertex.
    int n=0,x=0,y=0;
    for(int i=0;i<3;i++)for(int j=0;j<3;j++)
        if(f[i]==g[j]){++n;x=i;y=j;}
    if(n>1)return false;
    if(n==1)return cuts(v[f[(x+1)%3]],v[f[(x+2)%3]],v,g)
                 || cuts(v[g[(y+1)%3]],v[g[(y+2)%3]],v,f);
    for(int i=0;i<3;i++){
        if(cuts(v[f[i]],v[f[(i+1)%3]],v,g)
          ||cuts(v[g[i]],v[g[(i+1)%3]],v,f))return true;
    }
    return false;
}

bool separate(const Bounds& a,const Bounds& b) {
    for(int i=0;i<3;i++)if(a.lo[i]>b.hi[i] || a.hi[i]<b.lo[i])return true;
    return false;
}
}

extern "C" int audit(int n, const V* v, const int* faces, unsigned char* marked) {
    Surface tree(n,v,faces);
    if(int(tree.tris.size())!=n)return -1;
    // The shared BVH builder bounds triangles by a and a + edge.
    // Refit bottom-up to include the original float vertices exactly.
    for(auto it=tree.tree.rbegin();it!=tree.tree.rend();++it){
        if(it->left>=0){
            for(int j:{it->left,it->right}){
                const auto& child=tree.tree[j];
                for(int k=0;k<3;k++){
                    it->lo[k]=std::min(it->lo[k],child.lo[k]);
                    it->hi[k]=std::max(it->hi[k],child.hi[k]);
                }
            }
        }else for(int j=it->begin;j<it->end;j++){
            const int* t=faces+3*tree.tris[j].id;
            for(int k=0;k<3;k++)it->add(v[t[k]]);
        }
    }
    int pairs=0;
    for(const auto& tri:tree.tris){
        const int* t=faces+3*tri.id;
        Bounds box;
        for(int k=0;k<3;k++)box.add(v[t[k]]);
        int stack[64]={0},count=1;
        while(count){
            const auto& node=tree.tree[stack[--count]];
            if(separate(box,node))continue;
            if(node.left>=0){
                stack[count++]=node.left;
                stack[count++]=node.right;
                continue;
            }
            for(int j=node.begin;j<node.end;j++){
                int id=tree.tris[j].id;
                if(id<=tri.id)continue;
                const int* g=faces+3*id;
                Bounds b;
                for(int k=0;k<3;k++)b.add(v[g[k]]);
                if(separate(box,b) || !through(v,t,g))continue;
                marked[id]=marked[tri.id]=1;
                ++pairs;
            }
        }
    }
    return pairs;
}
