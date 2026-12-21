"""Pairs of half-resolution field grids and original colour sheets."""

FIELD_PARENTS = {
    "contourmaps": "contour",
    "half": "fine",
    "core": "multi",
    "scanmaps": "scan",
    "zonemaps": "zones",
    "localmaps": "local",
    "beachmaps": "beach",
    "recutmaps": "recut",
}

SLOPES = {
    "contourslope": "contourmaps",
    "zoneslope": "zonemaps",
    "recutslope": "recutmaps",
    "halfslope": "half",
}
PARENTS = {**FIELD_PARENTS, **{k: FIELD_PARENTS[r] for k, r in SLOPES.items()}}
