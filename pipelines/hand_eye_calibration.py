"""Eye-in-hand calibration using repeated observations of one fixed 3D point.

Model: P_base = R_base_tcp[i] @ (R_tcp_camera @ p_camera[i] + t_tcp_camera)
                + t_base_tcp[i]. Only training samples fit X and P_base.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

EULER_ORDERS = ("ZYX", "xyz", "ZYZ", "XYZ")


def split_indices(count, train_fraction=0.8, seed=42):
    if not 0 < train_fraction < 1:
        raise ValueError("计算比例必须在 0 与 1 之间")
    n_train = int(np.floor(count * train_fraction + 1e-9))
    if n_train < 6 or count - n_train < 3:
        raise ValueError("至少需要 6 帧计算、3 帧验证，请调整比例或增加数据")
    order = np.random.default_rng(seed).permutation(count)
    return np.sort(order[:n_train]), np.sort(order[n_train:])


def robot_rotations(abc_deg, order="ZYX"):
    if order not in EULER_ORDERS:
        raise ValueError("不支持的 ABC 旋转约定")
    # Uppercase = intrinsic, lowercase = extrinsic (SciPy convention).
    return Rotation.from_euler(order, abc_deg, degrees=True).as_matrix()


def _skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def _checked_arrays(points, rotations, translations):
    p, r, t = (np.asarray(a, dtype=float) for a in (points, rotations, translations))
    n = len(p)
    if p.shape != (n, 3) or r.shape != (n, 3, 3) or t.shape != (n, 3):
        raise ValueError("点和机器人位姿数组尺寸不匹配")
    if not all(np.isfinite(a).all() for a in (p, r, t)):
        raise ValueError("输入包含非有限坐标")
    if not np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=1e-7) or not np.allclose(np.linalg.det(r), 1):
        raise ValueError("机器人旋转矩阵无效")
    return p, r, t


def fit_fixed_point(points_mm, rotations, translations_mm):
    """Least squares with exact elimination of translations; no GUI or devices.

    Center camera points for conditioning. Optimize three rotation parameters,
    solving the six linear translation/fixed-point parameters at each step.
    Deterministic rotation starts use only training data, never validation data.
    """
    p, a, b = _checked_arrays(points_mm, rotations, translations_mm)
    if len(p) < 6:
        raise ValueError("计算集少于 6 帧")
    center = p.mean(axis=0)
    q = p - center
    spread = np.linalg.svd(q, compute_uv=False)
    if spread[0] < 1e-6 or spread[1] / spread[0] < 1e-6:
        raise ValueError("相机观测点几乎不变或共线，无法可靠确定旋转")
    d = np.concatenate((a, -np.broadcast_to(np.eye(3), a.shape)), axis=2).reshape(-1, 6)
    sv = np.linalg.svd(d, compute_uv=False)
    if sv[-1] / sv[0] < 1e-6:
        raise ValueError("机器人姿态退化：旋转变化不足或仅绕同一轴，平移不可唯一求解")
    pinv = np.linalg.pinv(d)

    def evaluate(rotvec):
        rotation = Rotation.from_rotvec(rotvec).as_matrix()
        fixed = (np.einsum("nij,nj->ni", a, q @ rotation.T) + b).ravel()
        linear = -pinv @ fixed
        return fixed + d @ linear, linear

    # Linear unconstrained rotation supplies an additional data-informed start.
    linear_design = np.concatenate((np.stack([np.kron(qi[None, :], ai) for qi, ai in zip(q, a)]).reshape(-1, 9), d), axis=1)
    unconstrained = np.linalg.lstsq(linear_design, -b.ravel(), rcond=None)[0][:9].reshape(3, 3, order="F")
    u, _, vt = np.linalg.svd(unconstrained)
    projected = u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt
    starts = [Rotation.from_matrix(projected), *Rotation.create_group("O")]
    best = None
    for start in starts:
        fit = least_squares(lambda v: evaluate(v)[0], start.as_rotvec(),
                            max_nfev=350, ftol=1e-11, xtol=1e-11, gtol=1e-10)
        if fit.success and np.isfinite(fit.cost) and (best is None or fit.cost < best.cost):
            best = fit
        if best is not None and best.cost < 1e-16:
            break
    if best is None:
        raise RuntimeError("求解未收敛，请检查位姿、单位及 ABC 约定")
    rotation = Rotation.from_rotvec(best.x).as_matrix()
    residual, linear = evaluate(best.x)
    translation = linear[:3] - rotation @ center
    target = linear[3:]

    # Local SO(3) Jacobian, scaled by observed point spread to compare units.
    length = np.sqrt(np.mean(np.sum(q * q, axis=1)))
    jac_rot = np.stack([-ai @ rotation @ _skew(qi) / length for qi, ai in zip(q, a)]).reshape(-1, 3)
    singular = np.linalg.svd(np.column_stack((jac_rot, d)), compute_uv=False)
    condition = float(singular[0] / max(singular[-1], np.finfo(float).tiny))
    if condition > 1e6:
        raise ValueError("计算集几何退化，无法可靠确定全部手眼参数，请增加不同方向的位姿")
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = rotation, translation
    return {"T_tcp_from_camera": transform.tolist(), "fixed_point_base_mm": target.tolist(),
            "scaled_jacobian_singular_values": singular.tolist(), "scaled_jacobian_condition": condition,
            "training_cost_mm2": float(np.sum(residual ** 2)), "optimizer": "variable_projection_multistart_OLS",
            "warning": "几何条件较差，建议补充位姿" if condition > 1000 else None}


def predict_base(points_mm, rotations, translations_mm, transform):
    p, a, b = _checked_arrays(points_mm, rotations, translations_mm)
    x = np.asarray(transform, dtype=float)
    return np.einsum("nij,nj->ni", a, p @ x[:3, :3].T + x[:3, 3]) + b


def error_metrics(errors):
    errors = np.asarray(errors, dtype=float)
    distances = np.linalg.norm(errors, axis=1)
    return {"count": len(errors), "rmse_mm": float(np.sqrt(np.mean(distances ** 2))),
            "mean_mm": float(distances.mean()), "median_mm": float(np.median(distances)),
            "p95_mm": float(np.percentile(distances, 95)), "max_mm": float(distances.max()),
            "axis_bias_mm": errors.mean(axis=0).tolist(),
            "axis_rmse_mm": np.sqrt(np.mean(errors ** 2, axis=0)).tolist()}


def calibrate_and_validate(points_raw, tcp_xyzabc, train_indices, validation_indices,
                           camera_unit="mm", euler_order="ZYX"):
    p, tcp = np.asarray(points_raw, float), np.asarray(tcp_xyzabc, float)
    n = len(p)
    if camera_unit not in ("mm", "m") or tcp.shape != (n, 6):
        raise ValueError("单位或 TCP 数组不正确")
    train, validation = np.asarray(train_indices), np.asarray(validation_indices)
    if (train.ndim != 1 or validation.ndim != 1 or not np.issubdtype(train.dtype, np.integer)
            or not np.issubdtype(validation.dtype, np.integer)):
        raise ValueError("分组索引必须为一维整数")
    if len(train) < 6 or len(validation) < 3:
        raise ValueError("至少需要 6 帧计算、3 帧验证")
    if not np.array_equal(np.sort(np.r_[train, validation]), np.arange(n)):
        raise ValueError("计算/验证集必须互斥且完整覆盖所有帧")
    p = p * (1000. if camera_unit == "m" else 1.)
    rotations = robot_rotations(tcp[:, 3:], euler_order)
    p, rotations, translations = _checked_arrays(p, rotations, tcp[:, :3])
    fit = fit_fixed_point(p[train], rotations[train], translations[train])
    predictions = predict_base(p, rotations, translations, fit["T_tcp_from_camera"])
    # Validation is compared to the TRAINING target, never to its own centroid.
    errors = predictions - np.array(fit["fixed_point_base_mm"])
    fit.update({"T_camera_from_tcp": np.linalg.inv(fit["T_tcp_from_camera"]).tolist(),
                "train_indices": train.tolist(), "validation_indices": validation.tolist(),
                "camera_unit_assumption": camera_unit, "robot_euler_order": euler_order,
                "predicted_points_base_mm": predictions.tolist(), "errors_base_mm": errors.tolist(),
                "error_norms_mm": np.linalg.norm(errors, axis=1).tolist(),
                "training_metrics": error_metrics(errors[train]), "validation_metrics": error_metrics(errors[validation]),
                "model": "eye_in_hand_single_fixed_point", "position_unit": "mm",
                "transform_definition": "p_tcp = R_tcp_from_camera @ p_camera + t_tcp_from_camera",
                "interpretation": "Fixed-point consistency, not independently measured absolute accuracy"})
    return fit
