"""One oriented, closed surface. Keep neck caps and hole fills explicit."""
import numpy as np
from scipy import ndimage as ndi
from scipy import sparse
from skimage.measure import marching_cubes


def volume(vertices, triangles):
    v = np.asarray(vertices, float)
    total = 0.
    for i in range(0, len(triangles), 120000):
        a,b,c = v[triangles[i:i+120000].T]
        total += np.einsum("ij,ij->", a, np.cross(b, c))
    return float(total / 6.)


def normals(vertices, triangles):
    n = np.zeros_like(vertices)
    for i in range(0, len(triangles), 120000):
        tri = triangles[i:i+120000]
        a, b, c = vertices[tri.T]
        val = np.cross(b-a,c-a)
        for k in range(3):
            np.add.at(n, tri[:,k], val)
    return n / np.maximum(1.e-12, np.linalg.norm(n, axis=1)[:,None])


def graph(triangles, count):
    # The other half of an interior edge is contributed by its other triangle.
    i, j, k = triangles.T
    weights = sparse.coo_matrix((np.ones(triangles.size, "f"),
        (np.hstack((i,j,k)), np.hstack((j,k,i)))), shape=(count, count)).tocsr()
    weights.sort_indices()
    return weights


def topology(vertices, faces):
    if (vertices.ndim != 2 or faces.ndim != 2 or vertices.shape[1] != 3 or faces.shape[1] != 3
            or faces.dtype.kind not in "ui" or faces.size == 0 or faces.min()<0
            or faces.max()>=len(vertices) or not np.isfinite(vertices).all()):
        raise ValueError("Invalid geometry")
    g = graph(faces,len(vertices))
    single = g.maximum(g.T)
    components = int(sparse.csgraph.connected_components(single, directed=False, return_labels=False))
    edges = single.nnz//2
    count_bad = int((g != g.T).nnz//2 + np.count_nonzero(g.data != 1))
    count_flat = 0
    min_area = np.inf
    for i in range(0, len(faces), 200000):
        a,b,c = vertices[faces[i:i+200000].T].astype(float)
        area = np.linalg.norm(np.cross(b-a, c-a),axis=1)*0.5
        count_flat += int(np.sum(area==0))
        min_area = min(min_area, float(area.min()))
    signed = volume(vertices, faces)
    return dict(vertices=len(vertices), faces=len(faces), edges=int(edges), badEdges=count_bad,
                degenerate=count_flat, minArea=min_area, components=components, volume=signed,
                euler=int(len(vertices)-edges+len(faces)),
                closed=bool(components == 1 and count_bad == 0 and not count_flat and signed > 0))


def average(tri, count):
    matrix = graph(tri, count)
    matrix.data /= np.repeat(np.maximum(1,np.diff(matrix.indptr)), np.diff(matrix.indptr))
    return matrix


def relax(v, t, pairs=3, amount=0.46):
    m = average(t,len(v))
    out = v.copy()
    for _ in range(pairs):
        for weight in (amount, -amount * 1.01):
            out += (m @ out - out) * weight
    return out


def largest(mask):
    labels,n = ndi.label(mask)
    if n==0:
        raise ValueError("Empty level set")
    if n==1:
        return mask
    counts = np.bincount(labels.ravel())
    return labels==(np.argmax(counts[1:])+1)


def exterior(field, origin, step, *, blur=0.8, close=0, pairs=3):
    """Constrain only the sign in unsupported bubbles. Retain the sub-voxel zero set."""
    if step<=0 or field.ndim != 3 or not np.isfinite(field).all():
        raise ValueError("Invalid distance field")
    z = ndi.gaussian_filter(np.float32(field), blur) if blur else np.float32(field).copy()
    # Make the end of a cropped solid explicit so no edge can lead off the grid.
    for axis in range(3):
        m = np.swapaxes(z, 0, axis)
        m[0]=m[-1]=max(step, float(np.max(m[0])),float(np.max(m[-1])))
    inside = largest(z<0)
    if close:
        inside = ndi.binary_closing(inside,iterations=close)
    # Discard internal cavities. Only keep the component connected to the outside.
    outside = largest(~inside)
    z[~outside & (z>=0)] = -step/2
    z[outside & (z<=0)] = step/2
    verts,tri,_,_ = marching_cubes(z,0.,allow_degenerate=False,method="lewiner")
    v = (verts.astype(float)*step + origin).astype("f")
    t = np.ascontiguousarray(tri, np.int32)
    if volume(v, t)<0:
        t = np.ascontiguousarray(t[:,::-1])
    v = relax(v,t,pairs=pairs)
    return v, t


def subdivide(v,t):
    """Split every shared edge once. Do not disconnect sensor boundaries."""
    k=len(v)
    p=t.astype(np.int64)
    r=np.roll(p,-1,axis=1)
    edges=np.minimum(p,r)*k+np.maximum(p,r)
    unique,index=np.unique(edges.ravel(), return_inverse=True)
    mid=((v[unique//k]+v[unique%k])*.5).astype("f")
    ids=index.astype(np.int32).reshape(-1,3)+k
    a,b,c=t.T
    i,j,l=ids.T
    faces=np.vstack([np.column_stack(triple) for triple in [(a,i,l),(b,j,i),(c,l,j),(i,j,l)]])
    return np.vstack([v,mid]),np.int32(faces)


def redistribute(v,t,passes=4,amount=.42,shrink=.1):
    """Tangential relaxation of the marching grid, damping high-frequency noise."""
    m=average(t,len(v))
    out=v.copy()
    for _ in range(passes):
        n=normals(out,t)
        update=m@out-out
        radial=np.einsum("ij,ij->i",update,n)
        out+=amount*(update-(1.-shrink)*radial[:,None]*n)
    return out

