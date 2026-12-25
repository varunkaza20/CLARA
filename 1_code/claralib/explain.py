"""Helpers shared by the explanation scripts: view partitions of a cached fold and their alignment."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def split_views(z):
    flat, sizes = z["views_flat"], z["view_sizes"]
    out, i = [], 0
    for s in sizes:
        out.append(set(int(v) for v in flat[i:i + s]))
        i += s
    return out


def align(views, ref):
    """Map the views of a fold onto the reference partition by maximal Jaccard overlap."""
    if len(views) != len(ref):
        return None
    J = np.array([[len(a & b) / len(a | b) for b in ref] for a in views])
    r, c = linear_sum_assignment(-J)
    return dict(zip(r, c))
