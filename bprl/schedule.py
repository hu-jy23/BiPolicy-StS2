"""Values that change with the bundle version.

A schedule is a list of [version, value] points, ascending by version. Between two points the value
moves linearly; before the first and after the last it is held flat. An empty list means "never
change", and the knob keeps its base value. Writing them as data rather than code means a schedule
can be changed at a restart without touching the training path, and the whole shape is visible in
the run's training.json.

    "combat_temperature": 1.0,
    "combat_temperature_schedule": [[8000, 1.0], [12000, 0.85]]

reads as: temperature 1.0 until version 8000, then down to 0.85 by version 12000, flat after that.
"""


def check(points, name, *, low=0.0, high=None):
    """Validate a schedule from the config. Returns the points as a tuple of (version, value)."""
    if type(points) is not list:
        raise ValueError(f"{name} must be a list of [version, value] points")
    out = []
    for item in points:
        if type(item) not in (list, tuple) or len(item) != 2:
            raise ValueError(f"{name} entries must be [version, value]")
        version, value = item
        if type(version) is not int or version < 0:
            raise ValueError(f"{name} versions must be non-negative integers")
        if type(value) not in (int, float) or value != value or value in (float("inf"), float("-inf")):
            raise ValueError(f"{name} values must be finite numbers")
        if value < low or (high is not None and value > high):
            raise ValueError(f"{name} values must lie in [{low}, {high if high is not None else '∞'}]")
        out.append((version, float(value)))
    if any(b[0] <= a[0] for a, b in zip(out, out[1:])):
        raise ValueError(f"{name} versions must be strictly ascending")
    return tuple(out)


def at(points, version, base):
    """The scheduled value at this bundle version, or `base` when there is no schedule."""
    if not points:
        return base
    if version <= points[0][0]:
        return points[0][1]
    for (v0, y0), (v1, y1) in zip(points, points[1:]):
        if version <= v1:
            span = v1 - v0
            return y1 if span <= 0 else y0 + (y1 - y0) * (version - v0) / span
    return points[-1][1]
