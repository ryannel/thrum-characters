"""Camera specifications and independent checks for new head turnarounds."""


def scaled_recipe(recipe):
    """Use the standard model scale when a portrait predates explicit pupil spans."""
    result = dict(recipe)
    result.setdefault("pupilSpanMm", 62.5)
    return result
