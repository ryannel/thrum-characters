// Use the same triangle tree and finite-segment tests as groom clearance.
// Count transverse crossings. Omit coplanar contact and shared edge fans.
// Coordinates are millimetres. The output marks both sides of each pair.
#include "../../pipeline/hair_segments.cpp"

extern "C" int crossings(int n, const V* v, const int* faces, unsigned char* marked) {
    Surface scene(n,v,faces);
    int pairs=0;
    for (const Tri& t:scene.tris) {
        const int* indices=faces+3*t.id;
        V a=v[indices[0]],b=v[indices[1]],c=v[indices[2]];
        Bounds box;
        box.add(a);box.add(b);box.add(c);
        int stack[64]={0},count=1;
        while(count){
            const auto& node=scene.tree[stack[--count]];
            if(box.lo[0]>node.hi[0] || box.hi[0]<node.lo[0] ||
               box.lo[1]>node.hi[1] || box.hi[1]<node.lo[1] ||
               box.lo[2]>node.hi[2] || box.hi[2]<node.lo[2]) continue;
            if(node.left>=0){
                stack[count++]=node.left;
                stack[count++]=node.right;
                continue;
            }
            for(int i=node.begin;i<node.end;i++){
                const auto& other=scene.tris[i];
                if(other.id<=t.id)continue;
                const int* j=faces+3*other.id;
                int common=0,x=0,y=0;
                for(int u=0;u<3;u++)for(int k=0;k<3;k++){
                    if(indices[u]==j[k]){common++;x=u;y=k;}
                }
                if(common>1)continue;
                if(common==1){
                    // The shared vertex is not a collision. A crossing
                    // away from it has to cut one of the opposite edges.
                    if(!pierces(v[indices[(x+1)%3]],v[indices[(x+2)%3]],other.a,other.e1,other.e2)
                        && !pierces(v[j[(y+1)%3]],v[j[(y+2)%3]],t.a,t.e1,t.e2))continue;
                }else if(!overlaps(other,a,b,c))continue;
                marked[t.id]=marked[other.id]=1;
                pairs++;
            }
        }
    }
    return pairs;
}
