"""Offline, partial-view registration for the labelled bevel sample. Units: mm."""
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from pipelines.bevel_model import face_classes, footprint, match_surfaces, surface_normals


@dataclass
class Pose:
    axes: np.ndarray  # camera columns along CAD X, CAD Z and CAD Y respectively
    origin: np.ndarray  # camera XYZ at CAD (0, 50, 0)
    score: float

    def local(self, points):
        return (points - self.origin) @ self.axes

    def camera(self, points):
        return points @ self.axes.T + self.origin


@dataclass
class Trace:
    stage: int = 0
    issue: str = ""
    roi: np.ndarray | None = None
    height: np.ndarray | None = None
    edge: np.ndarray | None = None
    lines: list = field(default_factory=list)
    corners: list = field(default_factory=list)
    candidates: list = field(default_factory=list)
    refined: Pose | None = None
    residual: np.ndarray | None = None
    labels: np.ndarray | None = None
    ambiguous: bool = False


def subset(points, maximum):
    return points[np.linspace(0, len(points)-1, min(len(points), maximum), dtype=int)]


def upper_plane(points, tolerance):
    """Compare dominant plane hypotheses using the one-sided 50 mm stock thickness."""
    rng = np.random.default_rng(17)
    points = subset(points, 5000).astype(float)
    pool = points
    hypotheses = []
    for _ in range(4):
        if len(pool) < 40:
            break
        best = np.zeros(len(pool), bool)
        for _ in range(120):
            a,b,c = pool[rng.choice(len(pool), 3, replace=False)]
            n = np.cross(b-a, c-a)
            n /= max(np.linalg.norm(n), 1e-10)
            support = abs((pool-a) @ n) < tolerance
            if support.sum() > best.sum():
                best = support
        if best.sum() < 35:
            break
        patch = pool[best]
        center = np.mean(patch, axis=0)
        _, spread, vectors = np.linalg.svd(patch-center, full_matrices=False)
        pool = pool[~best]
        if spread[1] < 3 * np.sqrt(len(patch)):
            continue
        n = vectors[-1]
        if n @ center > 0:
            n = -n
        h = (points-center) @ n
        slab = np.mean((h <= tolerance) & (h >= -50-tolerance))
        hypotheses.append((slab + .12*np.mean(abs(h)<tolerance), center, n))
    if not hypotheses:
        raise ValueError("上表面支持不足")
    _, center, n = max(hypotheses, key=lambda item:item[0])
    return center, n


def extract_edges(height, mask, tolerance):
    top = (mask & (abs(height) < tolerance)).astype(np.uint8)
    kernel = np.ones((5, 5), np.uint8)
    top = cv2.morphologyEx(top, cv2.MORPH_CLOSE, kernel)
    edge = cv2.morphologyEx(top, cv2.MORPH_GRADIENT, np.ones((3,3),np.uint8))
    edge[[0,-1],:] = 0
    edge[:,[0,-1]] = 0
    lines = cv2.HoughLinesP(edge, 1, np.pi/180, 20, minLineLength=35, maxLineGap=8)
    lines = [] if lines is None else sorted(lines[:,0].tolist(),
        key=lambda p:np.hypot(p[2]-p[0], p[3]-p[1]), reverse=True)[:24]
    return edge.astype(bool), lines


def coarse_poses(points, center, normal, directions, tolerance):
    """Vote with metric top/slope/root footprints at candidate rotations and translations."""
    e = np.array([1.,0.,0.])
    e -= (e @ normal)*normal
    if np.linalg.norm(e) < .1:
        e = np.cross([0.,1.,0.], normal)
    e /= np.linalg.norm(e)
    f = np.cross(e, normal)
    basis = np.column_stack((e, f, normal))
    obs = subset(points, 18000)
    planar = (obs-center) @ basis
    angles = list(range(0,360,10))
    for direction in directions:
        a,b = direction @ basis[:,:2]
        angle = np.rad2deg(np.arctan2(b,a))
        angles.extend(round((angle+offset)%360) for offset in (0,90,180,270))
    cell = 6.
    grid_x, grid_z = np.meshgrid(np.arange(-330,835,cell),np.arange(-330,336,cell))
    inner = footprint(grid_x,grid_z,230,725)
    top = footprint(grid_x,grid_z,265,760)
    outer = footprint(grid_x,grid_z,305,800)
    templates = [((top < 3)&(inner > -3)), (abs(top-10)<8), (abs(top-25)<8),
                 (abs(outer)<6)]
    groups = [abs(planar[:,2])<tolerance, (planar[:,2]<-4)&(planar[:,2]>-17),
              (planar[:,2]<=-17)&(planar[:,2]>-34), (planar[:,2]<=-34)&(planar[:,2]>=-51)]
    candidates = []
    for angle in sorted(set(angles)):
        rad = np.deg2rad(angle)
        rot = np.array([[np.cos(rad),-np.sin(rad)],[np.sin(rad),np.cos(rad)]])
        uv = planar[:,:2] @ rot
        low = uv.min(0)
        cells = np.rint((uv-low)/cell).astype(int)
        w,h = cells.max(0)+1
        if max(w,h)>450:
            continue
        vote = None
        for templ,group in zip(templates, groups):
            if group.sum()<8:
                continue
            raster = np.zeros((h,w),np.float32)
            x,z = cells[group].T
            raster[z,x] = 1
            raster /= raster.sum()
            padded = np.pad(templ.astype(np.float32),((h-1,h-1),(w-1,w-1)))
            cc = cv2.matchTemplate(padded,raster,cv2.TM_CCORR)
            vote = cc if vote is None else vote+cc
        if vote is None:
            continue
        axes = basis.copy()
        axes[:,:2] = basis[:,:2] @ rot
        for _ in range(2):
            z,x = np.unravel_index(vote.argmax(),vote.shape)
            offset = low - (np.array([x-w+1,z-h+1])*cell-330)
            pose = Pose(axes,center+axes[:,:2]@offset,0.)
            d,_ = match_surfaces(pose.local(subset(obs,1800)))
            pose.score = float(np.mean(np.minimum(d,15)))
            candidates.append(pose)
            cv2.circle(vote,(int(x),int(z)),8,-100,-1)
    best = []
    for pose in sorted(candidates,key=lambda p:p.score):
        if all(np.linalg.norm(pose.origin-p.origin)>30 or
               pose.axes[:,0] @ p.axes[:,0] < .98 for p in best):
            best.append(pose)
        if len(best)==4:
            break
    return best


def supported_corners(lines):
    corners = []
    for i,first in enumerate(lines):
        a,b = np.asarray(first,float).reshape(2,2)
        for second in lines[:i]:
            c,d = np.asarray(second,float).reshape(2,2)
            axes = np.column_stack((b-a,c-d))
            if abs(np.linalg.det(axes)) < .45*np.linalg.norm(b-a)*np.linalg.norm(c-d):
                continue
            u,v = np.linalg.solve(axes,c-a)
            point = a+u*(b-a)
            if min(np.linalg.norm(point-a),np.linalg.norm(point-b))>18:
                continue
            if min(np.linalg.norm(point-c),np.linalg.norm(point-d))>18:
                continue
            if all(np.linalg.norm(point-p)>8 for p in corners):
                corners.append(np.rint(point).astype(int))
    return corners


def refine(initial, points):
    # Rotate about the observed patch, even when far from the CAD origin.
    pivot = points.mean(0)
    def adjusted(params):
        r = Rotation.from_rotvec(params[:3]).as_matrix()
        return Pose(r@initial.axes, pivot+r@(initial.origin-pivot)+params[3:], 0.)
    def errors(params):
        return match_surfaces(adjusted(params).local(points))[0]
    fit = least_squares(errors,np.zeros(6),bounds=([-0.15]*3+[-30]*3,[0.15]*3+[30]*3),
                        loss="soft_l1", f_scale=2, max_nfev=40)
    pose = adjusted(fit.x)
    pose.score = float(np.mean(np.minimum(errors(fit.x),15)))
    return pose


def register(xyz, valid, mask, stop=7, tolerance=2., margin=10, candidate=0, previous=None,
             normals=None, valid_normals=None):
    """Return completed stages even if a later stage has insufficient evidence."""
    if xyz.shape != (*valid.shape,3) or mask.shape != valid.shape or not 0<=stop<=7:
        raise ValueError("CAD input dimensions or stage invalid")
    result = Trace()
    good = valid & np.isfinite(xyz).all(axis=2)
    mask = mask.astype(bool)
    if stop==0:
        return result
    result.roi = cv2.dilate(mask.astype(np.uint8),np.ones((2*margin+1,)*2,np.uint8)).astype(bool)
    result.stage = 1
    points = xyz[good & mask]
    if stop==1:
        return result
    if len(points)<100:
        result.issue = "有效工件点不足"
        return result
    try:
        center,normal = upper_plane(points,tolerance)
    except ValueError:
        result.issue = "上表面支持不足"
        return result
    height = np.full(valid.shape,np.nan,np.float32)
    use = result.roi & good
    height[use] = (xyz[use]-center) @ normal
    result.height = height
    result.stage = 2
    if stop==2:
        return result
    result.edge,result.lines = extract_edges(height,mask,tolerance)
    result.corners = supported_corners(result.lines)
    result.stage = 3
    if stop==3:
        return result
    directions = []
    for x,y,u,v in result.lines:
        if good[y,x] and good[v,u]:
            directions.append(xyz[v,u]-xyz[y,x])
    slab = mask & (height < tolerance*2) & (height > -54)
    points = xyz[slab]
    if len(points)<100:
        result.issue = "有效工件点不足"
        return result
    result.candidates = (previous.candidates if previous is not None else
                         coarse_poses(points,center,normal,directions,tolerance))
    if not result.candidates:
        result.issue = "没有可用位姿"
        return result
    result.stage = 4
    if stop==4:
        return result
    initial = result.candidates[candidate]
    # Balance coplanar top points against narrower depth bands during fine fitting.
    h = height[slab]
    groups = np.digitize(h,[-40,-20,-4])
    fit_points = np.vstack([subset(points[groups==i],500) for i in np.unique(groups)])
    result.refined = refine(initial,fit_points)
    result.ambiguous = (len(result.candidates)>1 and
                        result.candidates[1].score-result.candidates[0].score < 1.)
    pose = result.refined
    # A partial straight strip can slide even if the discrete voting grid
    # happened to return one dominant peak. Probe both in-plane directions.
    fitted = pose.local(fit_points)
    for shift in ([30,0,0],[-30,0,0],[0,30,0],[0,-30,0]):
        distance,_ = match_surfaces(fitted+shift)
        if np.mean(np.minimum(distance,15)) < pose.score+.35:
            result.ambiguous = True
    residual = np.full(valid.shape,np.nan,np.float32)
    labels = np.zeros(valid.shape,np.uint8)
    ids = np.flatnonzero(use)
    for block in np.array_split(ids,max(1,len(ids)//60000)):
        local = pose.local(xyz.reshape(-1,3)[block])
        d,faces = match_surfaces(local)
        residual.flat[block] = d
        # A surface seen from its back side cannot explain an observed pixel.
        cls = face_classes()[faces]
        origin = pose.local(np.zeros((1,3)))
        towards = origin-local
        expected = surface_normals(local,faces)
        supported = np.sum(towards*expected,axis=1)>0
        if normals is not None and valid_normals is not None:
            observed = normals.reshape(-1,3)[block] @ pose.axes
            agreement = abs(np.sum(observed*expected,axis=1))
            supported &= ~valid_normals.flat[block] | (agreement >= .75*np.linalg.norm(observed,axis=1))
        labels.flat[block] = np.where((d<=2*tolerance)&supported,cls,0)
    result.residual = residual
    result.stage = stop
    if stop>=6:
        result.labels = labels
    return result
