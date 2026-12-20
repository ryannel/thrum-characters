"""Limit a margin adjustment where it makes the exported surface intersect."""
import numpy as np
from swept import contacts
from base import catmull, triangles
from conform import neighbor


def backtrack(before, requested, project, faces, adjacency, *, expand=False):
    """Use colliding triangle supports to localise a line search in cage space.

    The test uses the same units, float32 round trip and triangulation as the
    output. A clean step returns the exact input unchanged. The final export
    and motion gates run independently, including after subsequent detail.
    """
    def bad(cage):
        pos = ((project@cage)*.001).astype('f').astype(float)*1000.
        return faces[contacts([pos],faces,[[0,0]])[0]]

    broken = bad(requested)
    record = dict(before=len(broken), after=len(broken), affected=0)
    if not len(broken):
        return requested,record
    support = np.unique(project[np.unique(broken)].indices)
    while True:
        influence = np.zeros(len(before))
        influence[support] = 1.
        # Feather through the adjacent rings, preserving the active supports.
        for _ in range(4):
            influence = .5*(influence+adjacency@influence)
            influence[support] = 1.
        delta = (requested-before)*influence[:,None]
        if not expand:
            break
        # With dense detail, restoring one contact can pull a neighbouring
        # margin through the opposite side. Include any new supports before
        # the line search. The support grows strictly on each retry.
        new = bad(requested-delta)
        if not len(new):
            break
        enlarged = np.union1d(support, project[np.unique(new)].indices)
        if len(enlarged)==len(support):
            break
        record.setdefault('expanded',[]).append(int(len(enlarged)-len(support)))
        support = enlarged
    record['affected'] = int(np.count_nonzero(np.any(delta!=0,axis=1)))
    # Start conservatively, then recover the largest tested safe step. A
    # failed proposal cannot replace the last known collision-free position.
    safe = None
    low,high = 0.,1.
    for gain in (0.,.5):
        proposed = requested-(1-gain)*delta
        if not len(bad(proposed)):
            safe,low = proposed,gain
        elif gain:
            high = gain
    if safe is None:
        raise ValueError('Unresolved margin intersection on subdivision')
    for _ in range(4):
        gain = .5*(low+high)
        proposed = requested-(1-gain)*delta
        if len(bad(proposed)):
            high = gain
        else:
            safe,low = proposed,gain
    record.update(after=0,gain=low,upperRejected=high)
    return safe,record


def resolve(body, proposed, *, expand=False):
    from .rig import patches
    ids, q, _ = patches(body)
    S, quads = catmull(len(ids),q)
    U, final = catmull(S.shape[0],quads)
    projection = (U @ S).tocsr()
    faces = triangles(final)
    position = projection @ proposed[ids]
    faces = faces[position[faces,1].min(1)>-148]
    safe, stats = backtrack(body[ids],proposed[ids],projection,faces,neighbor(len(ids),q),expand=expand)
    if not stats['before']:
        return proposed,stats
    result = proposed.copy()
    result[ids] = safe
    return result,stats
