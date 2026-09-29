"""Small Mech-Eye parameter adapter; no GUI and no implicit camera connection."""
import json
import math

from camera.capture import check, plain


PROTECTED_GROUPS = {"default", "calib"}
KINDS = ("int", "float", "bool", "enum", "roi", "range", "float_array",
         "roi_array", "profile_roi")
CLASSES = ("IntParameter", "FloatParameter", "BoolParameter", "EnumParameter",
           "RoiParameter", "RangeParameter", "FloatArrayParameter",
           "RoiArrayParameter", "ProfileRoiParameter")


def protected_group(name):
    return name.strip().casefold() in PROTECTED_GROUPS


def require_custom_group(name):
    if protected_group(name):
        raise ValueError(f"{name} 是受保护的相机内置组；请先新建参数组")


def read_value(result, action):
    status, value = result
    check(status, action)
    return value


def read_specs(group):
    """Return every advertised parameter, including unreadable/unsupported rows."""
    import mecheye.shared as sdk
    names = read_value(group.get_available_parameter_names(), "枚举参数")
    specs = []
    for name in sorted(names):
        row = dict(name=name, kind="unknown", value=None, writable=False,
                   description="", error="", limits={}, options={})
        try:
            p = group.get_parameter(name)
            kind_id = p.type()
            if not 0 <= kind_id < len(KINDS):
                raise ValueError(f"当前工具不支持 SDK 参数类型 {kind_id}")
            kind = row["kind"] = KINDS[kind_id]
            row["description"] = p.description()
            row["writable"] = bool(p.is_writable()) and hasattr(group, f"set_{kind}_value")
            if p.is_writable() and not hasattr(group, f"set_{kind}_value"):
                row["description"] += "\n当前 Python SDK 未提供此类型的写入接口，仅显示。"
            if not p.is_readable():
                raise ValueError("当前模式下不可读取；切换相关模式后刷新")
            row["value"] = plain(read_value(getattr(group, f"get_{kind}_value")(name), name))
            typed = getattr(sdk, CLASSES[kind_id]).convert_from_parameter(p)
            for attr in ("min", "max", "step", "unit"):
                method = getattr(typed, f"get_{attr}", None)
                if method:
                    try:
                        row["limits"][attr] = plain(read_value(method(), attr))
                    except (RuntimeError, TypeError, AttributeError):
                        pass  # A failed optional constraint must not hide the parameter.
            if kind == "enum":
                row["options"] = dict(read_value(typed.get_values(), "读取枚举选项"))
        except Exception as exc:
            row["error"] = str(exc)
            row["writable"] = False
        specs.append(row)
    return specs


def parse_value(spec, text):
    """Validate editor text before any SDK mutation; complex values use JSON."""
    kind = spec["kind"]
    value = json.loads(text)
    def integer(v):
        if type(v) is not int:
            raise ValueError("需要整数")
        return v
    def number(v):
        if type(v) not in (int, float) or not math.isfinite(v):
            raise ValueError("需要有限数值")
        return v
    if kind in ("int", "enum"):
        integer(value)
        if kind == "enum" and value not in spec["options"].values():
            raise ValueError("请选择相机提供的枚举值")
    elif kind == "float":
        number(value)
    elif kind == "bool":
        if type(value) is not bool:
            raise ValueError("需要 true 或 false")
    elif kind == "float_array":
        if not isinstance(value, list):
            raise ValueError("请输入 JSON 数组，例如 [5, 10, 20]")
        for item in value:
            number(item)
    elif kind in ("range", "roi", "profile_roi"):
        fields = {"range": ("min", "max"),
                  "roi": ("upper_left_x", "upper_left_y", "width", "height"),
                  "profile_roi": ("x_axis_center", "width", "height")}[kind]
        if not isinstance(value, dict) or set(value) != set(fields):
            raise ValueError("JSON 对象须包含：" + ", ".join(fields))
        for key in fields:
            (number if kind == "profile_roi" else integer)(value[key])
        if kind == "range" and value["min"] > value["max"]:
            raise ValueError("范围下限不得大于上限")
        if kind == "roi" and any(v < 0 for v in value.values()):
            raise ValueError("ROI 各项不得为负")
        if kind != "range" and (value["width"] < 0 or value["height"] < 0):
            raise ValueError("宽高不得为负")
    else:
        raise ValueError("当前 Python SDK 没有此类型的写入接口")
    numbers = ([value] if kind in ("int", "float") else value if kind == "float_array"
               else list(value.values()) if kind == "range" else [])
    limits = spec.get("limits", {})
    for item in numbers:
        for bound, compare in (("min", lambda a, b: a < b), ("max", lambda a, b: a > b)):
            if bound in limits and compare(item, limits[bound]):
                raise ValueError(f"值超出相机范围 {limits.get('min', '?')} ~ {limits.get('max', '?')}")
    return value


class ParameterSession:
    def __init__(self, camera):
        self.camera = camera

    def snapshot(self):
        manager = self.camera.user_set_manager()
        group = manager.current_user_set()
        return {"groups": list(read_value(manager.get_all_user_set_names(), "读取参数组")),
                "current": read_value(group.get_name(), "读取当前组"),
                "specs": read_specs(group)}

    def select(self, name):
        check(self.camera.user_set_manager().select_user_set(name), "装载参数组")

    def add(self, name):
        name = name.strip()
        if not name:
            raise ValueError("参数组名称不能为空")
        require_custom_group(name)
        manager = self.camera.user_set_manager()
        if name in read_value(manager.get_all_user_set_names(), "读取参数组"):
            raise ValueError("同名参数组已存在")
        check(manager.add_user_set(name), "新建参数组")
        self.select(name)
        check(manager.current_user_set().save_all_parameters_to_device(), "保存新参数组")

    def delete(self, name):
        require_custom_group(name)  # Enforced here as well as in the GUI.
        manager = self.camera.user_set_manager()
        current = read_value(manager.current_user_set().get_name(), "读取当前组")
        if current == name:
            names = list(read_value(manager.get_all_user_set_names(), "读取参数组"))
            fallback = next((n for n in names if protected_group(n)),
                            next((n for n in names if n != name), None))
            if fallback is None:
                raise ValueError("不能删除唯一的参数组")
            self.select(fallback)
        check(manager.delete_user_set(name), "删除参数组")

    def write(self, expected_group, spec, text):
        import mecheye.shared as sdk
        group = self.camera.user_set_manager().current_user_set()
        current = read_value(group.get_name(), "读取当前组")
        require_custom_group(current)
        if current != expected_group:
            raise ValueError("相机当前参数组已变化，请刷新后重试")
        p = group.get_parameter(spec["name"])
        if not p.is_writable() or not spec["writable"]:
            raise ValueError("此参数当前不可写，请刷新参数列表")
        value = parse_value(spec, text)
        kind = spec["kind"]
        if kind in ("range", "roi", "profile_roi"):
            obj = getattr(sdk, {"range": "RangeInt", "roi": "ROI", "profile_roi": "ProfileROI"}[kind])()
            for key, item in value.items():
                setattr(obj, key, item)
            value = obj
        check(getattr(group, f"set_{kind}_value")(spec["name"], value), "写入参数")
        # Read back actual device value; the SDK remains authoritative for coupled constraints.
        actual = plain(read_value(getattr(group, f"get_{kind}_value")(spec["name"]), "回读参数"))
        try:
            check(group.save_all_parameters_to_device(), "保存参数组")
        except Exception as exc:
            raise RuntimeError(f"实时值已写入，但持久保存失败：{exc}；请刷新检查") from exc
        return actual
