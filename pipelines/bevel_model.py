"""Analytic trimmed surfaces for the single labelled D-shaped IGES (CAD mm)."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from project_paths import ROOT

MODEL_DIR = ROOT / "reports" / "sampling_plan_20261106"
MODEL_HASH = "c265cc8aebb652e1eb6ad80c1af78e16b83a1e179fc013722804300c47934a0d"


@lru_cache(maxsize=1)
def face_classes():
    labels = json.loads((MODEL_DIR / "model_face_labels.json").read_text("utf-8"))
    if labels["model_sha256"] != MODEL_HASH:
        raise ValueError("Unsupported bevel model fingerprint")
    lookup = np.zeros(430, np.uint8)
    for cls, name in enumerate(("top", "bevel", "root", "other"), 1):
        lookup[labels["faces"][name]] = cls
    return lookup


def outline(radius, end, height):
    angle = np.linspace(np.pi / 2, 3 * np.pi / 2, 121)
    arc = np.column_stack((radius * np.cos(angle), radius * np.sin(angle)))
    corners = [arc[-1], [end, -radius], [end, radius], arc[0]]
    path = np.vstack([arc] + [np.linspace(a, b, 100)[1:] for a, b in zip(corners, corners[1:])])
    return np.column_stack((path, np.full(len(path), height)))


# Local columns are CAD X, CAD Z, and height relative to the top (CAD Y - 50).
RIMS = (outline(265, 760, 0), outline(305, 800, -40),
        outline(305, 800, -50), outline(230, 725, 0))


def footprint(x, z, radius, end):
    """Signed horizontal distance to a D contour, including its two square corners."""
    side = np.abs(z) - radius
    cap = x - end
    corner = np.hypot(np.maximum(side, 0), np.maximum(cap, 0))
    return np.where(x < 0, np.hypot(x, z) - radius,
                    np.minimum(np.maximum(side, cap), 0) + corner)


def match_surfaces(local):
    """Distances to bounded CAD faces in mm. Return closest distance and IGES ID."""
    x, z, h = local.T
    outer = footprint(x, z, 305, 800)
    inner = footprint(x, z, 230, 725)
    top = footprint(x, z, 265, 760)
    # Cross-section of the bevel follows the offset D contours, including the
    # planar end/side junction. Clamp the sloped segment at both endpoints.
    t = np.clip((top - h) / 2, 0, 40)
    slope = np.hypot(footprint(x, z, 265 + t, 760 + t), h + t)
    dh = np.maximum(h, np.maximum(-50 - h, 0))
    distances = np.stack((np.hypot(h, np.maximum(np.maximum(top, -inner), 0)),
                          slope, np.hypot(outer, np.maximum(h+40, np.maximum(-50-h, 0))),
                          np.hypot(inner, dh),
                          np.hypot(h+50, np.maximum(np.maximum(outer, -inner), 0))))
    kind = distances.argmin(axis=0)
    def segment(radius, end, arc, cap, minus, plus):
        return np.where(x < 0, arc, np.where(x-end > np.abs(z)-radius, cap,
                                              np.where(z < 0, minus, plus)))
    faces = np.choose(kind, [207, segment(265,760,175,323,389,429),
                             segment(305,800,149,345,367,409),
                             segment(230,725,257,301,229,279),123])
    return distances.min(axis=0), faces


def surface_normals(local, faces):
    """Outward unit normal of a matched CAD face in (X, Z, height) coordinates."""
    x,z,_ = local.T
    normals = np.zeros_like(local)
    radial = np.isin(faces,[149,175,257])
    normals[radial,:2] = local[radial,:2] / np.maximum(np.hypot(x[radial],z[radial])[:,None],1e-9)
    normals[np.isin(faces,[323,345,301]),0] = 1
    normals[np.isin(faces,[367,389,229]),1] = -1
    normals[np.isin(faces,[409,429,279]),1] = 1
    normals[np.isin(faces,[229,257,279,301])] *= -1
    normals[np.isin(faces,[175,323,389,429,207]),2] = 1
    normals[faces==123,2] = -1
    return normals / np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-9)
