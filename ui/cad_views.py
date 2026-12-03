"""CAD inspection layers on the aligned image grid. All display colours are RGB."""
import cv2
import numpy as np

from pipelines.bevel_model import RIMS, footprint

PALETTE = np.uint8([[0,0,0],[76,171,245],[247,159,53],[226,70,132],[145,157,168]])


def layers(trace, stage, sample, mask, tolerance):
    """Same RGB overlay drives both the image and original-index cloud colouring."""
    rgb = sample.aligned_bgr[...,::-1].copy()
    def tint(selection, color):
        rgb[selection] = .40*rgb[selection] + .60*color
    if stage==0:
        return rgb
    if stage==1:
        for region,color in ((trace.roi,(255,180,50)),(mask,(70,230,170))):
            contours,_ = cv2.findContours(region.astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(rgb,contours,-1,color,3)
        rgb[trace.roi & ~sample.valid_aligned] = (190,66,130)
    elif stage in (2,3):
        support = abs(trace.height)<=tolerance
        tint(support,PALETTE[1])
        if stage==3:
            rgb[trace.edge] = (255,212,40)
            for x,y,u,v in trace.lines:
                cv2.line(rgb,(x,y),(u,v),(229,89,39),2)
            for point in trace.corners:
                cv2.drawMarker(rgb,tuple(point),(252,246,255),cv2.MARKER_DIAMOND,16,3)
    elif stage==5:
        valid = np.isfinite(trace.residual)
        d = np.nan_to_num(trace.residual).clip(0,10)
        heat = cv2.applyColorMap((d*25.5).astype(np.uint8),cv2.COLORMAP_TURBO)[...,::-1]
        tint(valid,heat[valid])
    elif stage>=6:
        assigned = trace.labels>0
        tint(assigned,PALETTE[trace.labels[assigned]])
    return rgb


def rim_paths(sample, pose):
    """Project camera XYZ through saved SDK depth-to-texture calibration."""
    calib = sample.calibration
    tex = calib["texture"]
    k = tex["camera_matrix"]
    matrix = np.array([[k["fx"],0,k["cx"]],[0,k["fy"],k["cy"]],[0,0,1]],float)
    dist = tex["camera_distortion"]
    extr = calib["depth_to_texture"]
    paths = []
    for rim in RIMS:
        camera = pose.camera(rim)
        texture = camera @ np.asarray(extr["rotation"]).T + extr["translation_mm"]
        pts,_ = cv2.projectPoints(texture,np.zeros(3),np.zeros(3),matrix,
                                  np.array([dist[k] for k in ("k1","k2","p1","p2","k3")]))
        uv = np.rint(pts[:,0].clip(-100000,100000)).astype(int)
        paths.append((camera,uv,texture[:,2]>0))
    return paths


def draw_rims(rgb, paths):
    for (_,uv,front),color in zip(paths,[(100,205,255),(255,178,55),(238,97,158),(174,182,190)]):
        for i in range(0,len(uv)-1,2):
            if front[i:i+2].all():
                cv2.line(rgb,tuple(uv[i]),tuple(uv[i+1]),color,2,cv2.LINE_AA)


def section(sample, trace, uv):
    """Slice along the local outer-boundary normal, including unknown measured points."""
    u,v = uv
    if not sample.valid_aligned[v,u] or not trace.roi[v,u]:
        return None
    pose = trace.refined
    anchor = pose.local(sample.xyz_aligned_mm[v,u])
    x,z,h = anchor
    if x<0:
        outward = np.array([x,z]) / max(np.hypot(x,z),1e-6)
    elif x-760 > abs(z)-265:
        outward = np.array([1.,0.])
    else:
        outward = np.array([0.,np.sign(z) or 1])
    base = anchor[:2]-footprint(x,z,265,760)*outward
    tangent = np.array([-outward[1],outward[0]])
    ids = np.flatnonzero(trace.roi & sample.valid_aligned)
    local = pose.local(sample.xyz_aligned_mm.reshape(-1,3)[ids])
    delta = local[:,:2]-base
    along = delta@outward
    kept = (abs(delta@tangent)<2.5)&(along>=-35)&(along<=62)&(local[:,2]>=-65)&(local[:,2]<=15)
    return along[kept],local[kept,2],trace.labels.flat[ids[kept]]


def section_breaks(offset, height):
    """Fit observed line interiors independently within broad CAD-guided windows.

    Skip an intersection when its adjacent observed segments lack spatial support.
    """
    def line(x,y,lo,hi,min_span):
        keep = (x>=lo)&(x<=hi)
        x,y = x[keep],y[keep]
        if len(x)<10 or np.ptp(x)<min_span:
            return None
        for _ in range(2):
            a,b = np.polyfit(x,y,1)
            error = abs(y-a*x-b)
            keep = error <= max(1.,3*np.median(error))
            if keep.sum()<10 or np.ptp(x[keep])<min_span:
                return None
            x,y = x[keep],y[keep]
        return np.polyfit(x,y,1)
    top = abs(height)<7
    slope = abs(height+offset)<8
    root = abs(offset-40)<7
    upper = line(offset[top],height[top],-28,-4,8)
    bevel = line(offset[slope],height[slope],5,34,15)
    wall = line(height[root],offset[root],-49,-42,3)
    points = []
    if bevel is None:
        return points
    a,b = bevel
    if upper is not None and abs(upper[0]-a)>.3:
        x = (b-upper[1])/(upper[0]-a)
        points.append((0.,x,a*x+b))
    if wall is not None and abs(1-wall[0]*a)>.3:
        x = (wall[0]*b+wall[1])/(1-wall[0]*a)
        points.append((40.,x,a*x+b))
    return points
