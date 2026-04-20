import json
import math
import re
import ssl
import struct
import urllib.error
import urllib.request
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import trimesh
except Exception:  # noqa: BLE001
    trimesh = None


DEFAULT_ARK_ENDPOINT = "https://ark.cn-beijing.volces.com/api/v3/chat/completions"
FALLBACK_ARK_ENDPOINT = "https://operator.las.cn-beijing.volces.com/api/v1/chat/completions"
DEFAULT_MODEL = "doubao-1-5-pro-32k-250115"


PRIMARY_LABELS = {
    "laptop",
    "monitor",
    "keyboard",
    "mouse",
    "screen",
    "pc",
}

DISPLAY_LABELS = {"monitor", "screen"}
INTERACTION_LABELS = {"keyboard", "mouse"}
READING_LABELS = {"book", "notebook"}
CUP_LABELS = {"cup", "mug"}

VALID_REGIONS = {
    "back_left",
    "back_center",
    "back_right",
    "center_left",
    "center",
    "center_right",
    "front_left",
    "front_center",
    "front_right",
}

VALID_FACING = {"user", "left", "right", "none"}

SUPPORT_LABELS = {
    "desk",
    "table",
    "desktop",
    "counter",
    "shelf",
    "platform",
}

SECONDARY_OFFSETS = [
    (-26.0, 8.0, 2.0),
    (24.0, 7.5, -2.0),
    (-18.0, 8.5, -16.0),
    (18.0, 8.5, 15.0),
    (-32.0, 8.0, -14.0),
    (30.0, 8.0, 12.0),
]

GLTF_COMPONENT_TYPE_SIZE = {
    5120: 1,  # BYTE
    5121: 1,  # UNSIGNED_BYTE
    5122: 2,  # SHORT
    5123: 2,  # UNSIGNED_SHORT
    5125: 4,  # UNSIGNED_INT
    5126: 4,  # FLOAT
}

GLTF_TYPE_COMPONENTS = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}

AXIS_INDEX = {"x": 0, "y": 1, "z": 2}

TARGET_DIM_RULES = {
    "laptop": [("x", 34.0), ("z", 24.0)],
    "monitor": [("x", 60.0), ("y", 38.0)],
    "keyboard": [("x", 45.0), ("z", 18.0)],
    "mouse": [("x", 12.0), ("z", 7.0)],
    "cup": [("x", 9.0), ("y", 11.0)],
    "mug": [("x", 10.0), ("y", 11.0)],
    "book": [("x", 24.0), ("z", 18.0)],
    "notebook": [("x", 26.0), ("z", 19.0)],
}

TARGET_MAX_DIM_CM = {
    "laptop": 34.0,
    "monitor": 60.0,
    "keyboard": 45.0,
    "mouse": 12.0,
    "cup": 11.0,
    "mug": 12.0,
    "book": 24.0,
    "notebook": 26.0,
}


def generate_scene_layout(
    api_key: str,
    input_payload: Dict[str, Any],
    model: str = DEFAULT_MODEL,
    endpoint: str = DEFAULT_ARK_ENDPOINT,
    timeout_seconds: int = 45,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    输入 API key 与任务 JSON，输出最终摆放结果 JSON。

    当前版本采用三段式方案：
    1. AI 先输出布局规划 layout_plan，决定每个物体应落在哪个桌面区域；
    2. 规则层根据几何尺寸、稳定姿态和碰撞约束解算具体坐标；
    3. 最后再做一次输出校验，保证返回结构稳定。
    """
    _log(verbose, f"Start task: {input_payload.get('task_id', 'task_unknown')}")
    normalized = _normalize_input(input_payload)
    _log(verbose, f"Normalized {len(normalized['models'])} models, style_tags={normalized['style_tags']}")
    style_profile = _build_style_profile(normalized["style_tags"])
    _log(verbose, f"Derived style profile: {style_profile}")

    geometry_meta = _extract_scene_geometry(normalized, verbose=verbose)
    default_layout_plan = _build_default_layout_plan(normalized, style_profile)
    _log(verbose, f"Default layout plan built for {len(default_layout_plan['object_plan'])} objects")

    layout_plan = default_layout_plan
    if api_key.strip():
        _log(verbose, f"Try AI layout planning with model={model}, endpoint={endpoint}")
        ai_layout_plan = _refine_layout_plan_with_ark(
            api_key=api_key.strip(),
            input_payload=normalized,
            default_layout_plan=default_layout_plan,
            geometry_meta=geometry_meta,
            style_profile=style_profile,
            model=model,
            endpoint=endpoint,
            timeout_seconds=timeout_seconds,
            verbose=verbose,
        )
        layout_plan = _merge_and_validate_layout_plan(
            default_layout_plan,
            ai_layout_plan,
            normalized,
            verbose=verbose,
        )
    else:
        _log(verbose, "API key is empty, skip AI planning and use default layout plan")

    heuristic_output = _build_rule_based_layout(normalized, style_profile)
    _log(verbose, "Rule-based placement shell generated")
    heuristic_output = _apply_geometry_to_layout(
        heuristic_output,
        normalized,
        geometry_meta,
        style_profile,
        layout_plan,
        verbose=verbose,
    )
    _log(verbose, "Geometry constraints applied to layout plan")

    final_output = _merge_and_validate_output(
        heuristic_output,
        normalized,
        geometry_meta,
        style_profile,
        layout_plan,
        verbose=verbose,
    )
    _log(verbose, f"Finished task: {final_output['task_id']}, placements={len(final_output['placements'])}")
    return final_output


def read_glb_geometry_info(model_path: str, label: str = "") -> Optional[Dict[str, Any]]:
    path = Path(model_path)
    if not path.exists():
        return None
    return _read_glb_geometry(path, label=label, verbose=False)


def _normalize_input(input_payload: Dict[str, Any]) -> Dict[str, Any]:
    payload = deepcopy(input_payload)
    payload.setdefault("task_id", "task_unknown")
    payload.setdefault("style_tags", [])
    payload.setdefault("budget_tier", "medium")
    payload.setdefault("background_model_url", "")
    payload["models"] = payload.get("models", [])

    normalized_models = []
    for index, model in enumerate(payload["models"]):
        normalized_models.append(
            {
                "object_id": model.get("object_id", f"obj_{index + 1:03d}"),
                "label": str(model.get("label", "object")).strip().lower(),
                "model_url": model.get("model_url", ""),
            }
        )
    payload["models"] = normalized_models
    payload["style_tags"] = [str(tag).strip().lower() for tag in payload["style_tags"]]
    payload["budget_tier"] = str(payload["budget_tier"]).strip().lower()
    return payload


def _build_default_layout_plan(input_payload: Dict[str, Any], style_profile: Dict[str, float]) -> Dict[str, Any]:
    models = input_payload["models"]
    labels = {model["label"] for model in models}
    ids_by_label = {model["label"]: model["object_id"] for model in models}
    has_monitor = any(label in DISPLAY_LABELS for label in labels)
    has_laptop = "laptop" in labels

    density = "balanced"
    if style_profile["lateral_spread"] >= 1.08:
        density = "airy"
    elif style_profile["lateral_spread"] <= 0.94:
        density = "compact"

    scene_intent = {
        "layout_style": "_".join(input_payload["style_tags"]) or "neutral",
        "density": density,
        "focus_region": "back_center",
    }

    object_plan = []
    for model in models:
        label = model["label"]
        region = _infer_default_region(label, has_monitor, has_laptop)
        facing = _infer_default_facing(label)
        near = _infer_default_near(label, labels, ids_by_label)
        avoid = _infer_default_avoid(label, labels, ids_by_label)
        object_plan.append(
            {
                "object_id": model["object_id"],
                "region": region,
                "anchor": "desk_surface",
                "facing": facing,
                "near": near,
                "avoid": avoid,
                "priority": _infer_default_priority(label),
            }
        )

    return {
        "scene_intent": scene_intent,
        "object_plan": object_plan,
    }


def _infer_default_region(label: str, has_monitor: bool, has_laptop: bool) -> str:
    if label in DISPLAY_LABELS:
        return "back_center"
    if label == "laptop":
        return "front_left" if has_monitor else "center"
    if label == "keyboard":
        return "front_right" if has_monitor and has_laptop else "front_center"
    if label == "mouse":
        return "front_right"
    if label in READING_LABELS:
        return "back_left"
    if label in CUP_LABELS:
        return "back_right"
    return "center_right"


def _infer_default_facing(label: str) -> str:
    if label in DISPLAY_LABELS or label == "laptop":
        return "user"
    if label in READING_LABELS or label in CUP_LABELS:
        return "none"
    return "user"


def _infer_default_near(label: str, labels: set[str], ids_by_label: Dict[str, str]) -> List[str]:
    near_labels: List[str] = []
    if label == "keyboard":
        if "mouse" in labels:
            near_labels.append(ids_by_label["mouse"])
    elif label == "mouse":
        if "keyboard" in labels:
            near_labels.append(ids_by_label["keyboard"])
    elif label == "laptop" and any(item in DISPLAY_LABELS for item in labels):
        if "monitor" in ids_by_label:
            near_labels.append(ids_by_label["monitor"])
    return near_labels


def _infer_default_avoid(label: str, labels: set[str], ids_by_label: Dict[str, str]) -> List[str]:
    avoid_labels: List[str] = []
    if label in READING_LABELS:
        for item in ("keyboard", "mouse"):
            if item in labels:
                avoid_labels.append(ids_by_label[item])
    elif label in CUP_LABELS:
        for item in ("laptop", "keyboard"):
            if item in labels:
                avoid_labels.append(ids_by_label[item])
    return avoid_labels


def _infer_default_priority(label: str) -> int:
    if label in DISPLAY_LABELS:
        return 1
    if label == "laptop":
        return 2
    if label in INTERACTION_LABELS:
        return 3
    if label in READING_LABELS:
        return 4
    return 5


def _build_rule_based_layout(input_payload: Dict[str, Any], style_profile: Dict[str, float]) -> Dict[str, Any]:
    models = input_payload["models"]
    style_tags = set(input_payload["style_tags"])
    task_id = input_payload["task_id"]
    background_url = input_payload["background_model_url"]

    primary_models = [item for item in models if item["label"] in PRIMARY_LABELS]
    secondary_models = [item for item in models if item["label"] not in PRIMARY_LABELS]

    placements: List[Dict[str, Any]] = []

    center_y = 8.0
    primary_depth_step = 12.0 * style_profile["depth_spread"]

    for index, model in enumerate(primary_models):
        x_pos = 0.0
        z_pos = 0.0
        if model["label"] == "monitor":
            x_pos = 0.0
            z_pos = -primary_depth_step * 0.8
        elif model["label"] == "keyboard":
            x_pos = 0.0
            z_pos = primary_depth_step * 0.9
        elif model["label"] == "mouse":
            x_pos = 18.0 * style_profile["lateral_spread"]
            z_pos = primary_depth_step * 0.8
        elif model["label"] == "laptop":
            x_pos = 0.0
            z_pos = 0.0
        else:
            x_pos = ((index % 2) * 10.0 - 5.0) * style_profile["lateral_spread"]
            z_pos = index * 4.0 * style_profile["depth_spread"]

        placements.append(
            _make_placement(
                model=model,
                position=[x_pos, center_y, z_pos],
                rotation=[0.0, 0.0, 0.0],
                scale=1.0,
                move_range_cm=_default_move_range(x_pos, center_y),
            )
        )

    secondary_index = 0
    for model in secondary_models:
        if model["label"] in SUPPORT_LABELS:
            continue
        offset = SECONDARY_OFFSETS[secondary_index % len(SECONDARY_OFFSETS)]
        secondary_index += 1

        rotation_y = 0.0

        y_value = offset[1] + style_profile["height_bias"]
        x_value = offset[0] * style_profile["lateral_spread"]
        z_value = offset[2] * style_profile["depth_spread"]

        placements.append(
            _make_placement(
                model=model,
                position=[x_value, y_value, z_value],
                rotation=[0.0, rotation_y, 0.0],
                scale=1.0,
                move_range_cm=_default_move_range(x_value, y_value),
            )
        )

    return {
        "task_id": task_id,
        "background_url": background_url,
        "placements": placements,
    }


def _make_placement(
    model: Dict[str, Any],
    position: List[float],
    rotation: List[float],
    scale: float,
    move_range_cm: Dict[str, float],
) -> Dict[str, Any]:
    return {
        "object_id": model["object_id"],
        "model_url": model["model_url"],
        "position": [_round_number(value) for value in position],
        "rotation": [_round_number(value) for value in rotation],
        "scale": _round_number(scale),
        "move_range_cm": {key: _round_number(value) for key, value in move_range_cm.items()},
    }


def _default_move_range(x_value: float, y_value: float) -> Dict[str, float]:
    return {
        "x_min": x_value - 8.0,
        "x_max": x_value + 8.0,
        "y_min": max(0.0, y_value - 4.0),
        "y_max": y_value + 4.0,
    }


def _extract_scene_geometry(input_payload: Dict[str, Any], verbose: bool = False) -> Dict[str, Any]:
    geometry: Dict[str, Any] = {"background": None, "objects": {}}

    background_path = _coerce_local_path(input_payload.get("background_model_url", ""))
    if background_path:
        _log(verbose, f"Parsing background GLB: {background_path}")
        geometry["background"] = _read_glb_geometry(background_path, label="background", verbose=verbose)
        if geometry["background"]:
            bbox = geometry["background"]["bbox_cm"]["size"]
            _log(verbose, f"Background bbox size(cm): {bbox}")
    else:
        _log(verbose, "Background model is not a local path, skip GLB geometry parsing")

    for model in input_payload.get("models", []):
        model_path = _coerce_local_path(model.get("model_url", ""))
        if model_path:
            _log(verbose, f"Parsing object GLB: {model['object_id']} ({model['label']}) -> {model_path}")
            geometry["objects"][model["object_id"]] = _read_glb_geometry(model_path, label=model["label"], verbose=verbose)
            if geometry["objects"][model["object_id"]]:
                bbox = geometry["objects"][model["object_id"]]["bbox_cm"]["size"]
                _log(verbose, f"Object {model['object_id']} bbox size(cm): {bbox}")
        else:
            _log(verbose, f"Object {model['object_id']} model_url is not a local path, skip geometry parsing")
            geometry["objects"][model["object_id"]] = None
    return geometry


def _apply_geometry_to_layout(
    draft_output: Dict[str, Any],
    input_payload: Dict[str, Any],
    geometry_meta: Dict[str, Any],
    style_profile: Dict[str, float],
    layout_plan: Dict[str, Any],
    verbose: bool = False,
) -> Dict[str, Any]:
    layout = deepcopy(draft_output)
    model_by_id = {model["object_id"]: model for model in input_payload["models"]}
    background_geometry = geometry_meta.get("background") or {}
    surface_y = _estimate_surface_y(background_geometry)
    usable_x, usable_z = _estimate_usable_surface_ranges(background_geometry)
    size_by_id: Dict[str, List[float]] = {}

    for placement in layout["placements"]:
        object_id = placement["object_id"]
        model_info = model_by_id[object_id]
        obj_geometry = geometry_meta["objects"].get(object_id) or {}

        scale = _compute_scale_from_geometry(model_info["label"], obj_geometry, style_profile)
        placement["scale"] = _round_number(scale)

        size_cm = _scaled_dimensions_cm(obj_geometry, scale)
        size_by_id[object_id] = size_cm
        position = placement["position"]
        position[1] = _round_number(surface_y + size_cm[1] / 2.0)

        clamped_x = _clamp(position[0], usable_x[0] + size_cm[0] / 2.0, usable_x[1] - size_cm[0] / 2.0)
        clamped_z = _clamp(position[2], usable_z[0] + size_cm[2] / 2.0, usable_z[1] - size_cm[2] / 2.0)
        placement["position"] = [_round_number(clamped_x), _round_number(position[1]), _round_number(clamped_z)]
        placement["move_range_cm"] = _compute_move_range(
            center=placement["position"],
            size_cm=size_cm,
            usable_x=usable_x,
            surface_y=surface_y,
        )
        _log(
            verbose,
            (
                f"Placement {object_id}: scale={placement['scale']}, "
                f"size_cm={size_cm}, position={placement['position']}, "
                f"move_range={placement['move_range_cm']}"
            ),
        )

    _apply_layout_plan_positions(
        layout["placements"],
        size_by_id,
        model_by_id,
        layout_plan,
        usable_x,
        usable_z,
        style_profile,
        verbose=verbose,
    )
    _enforce_semantic_rotations(
        layout["placements"],
        model_by_id,
        geometry_meta["objects"],
        layout_plan,
        verbose=verbose,
    )
    _resolve_desktop_overlaps(
        layout["placements"],
        size_by_id,
        model_by_id,
        layout_plan,
        usable_x,
        usable_z,
        verbose=verbose,
    )
    for placement in layout["placements"]:
        object_id = placement["object_id"]
        size_cm = size_by_id[object_id]
        placement["position"][1] = _round_number(surface_y + size_cm[1] / 2.0)
        placement["move_range_cm"] = _compute_move_range(
            center=placement["position"],
            size_cm=size_cm,
            usable_x=usable_x,
            surface_y=surface_y,
        )

    return layout


def _refine_layout_plan_with_ark(
    api_key: str,
    input_payload: Dict[str, Any],
    default_layout_plan: Dict[str, Any],
    geometry_meta: Dict[str, Any],
    style_profile: Dict[str, float],
    model: str,
    endpoint: str,
    timeout_seconds: int,
    verbose: bool = False,
) -> Optional[Dict[str, Any]]:
    prompt = _build_layout_plan_prompt(input_payload, default_layout_plan, geometry_meta, style_profile)
    request_payload = {
        "model": model,
        "temperature": 0.2,
        "messages": [
            {
                "role": "system",
                "content": (
                    "你是一个3D场景布局规划器。"
                    "你负责先决定物体应落在桌面的哪个区域，以及物体之间的关系。"
                    "你不能输出最终坐标，只能输出布局规划 JSON。"
                    "你只能返回JSON，不能返回解释。"
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
    }

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    endpoints = [endpoint]
    if endpoint != FALLBACK_ARK_ENDPOINT:
        endpoints.append(FALLBACK_ARK_ENDPOINT)

    last_error = None
    for current_endpoint in endpoints:
        try:
            _log(verbose, f"Calling AI planning endpoint: {current_endpoint}")
            raw_response = _post_json(
                url=current_endpoint,
                payload=request_payload,
                headers=headers,
                timeout_seconds=timeout_seconds,
            )
            _log(verbose, "AI layout plan response received")
            content = _extract_message_content(raw_response)
            if not content:
                _log(verbose, "AI response content is empty, try next endpoint")
                continue
            parsed = _extract_json_object(content)
            if parsed is not None:
                _log(verbose, "AI layout plan JSON parsed successfully")
                return parsed
            _log(verbose, "AI returned content but JSON parse failed, try next endpoint")
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            _log(verbose, f"AI endpoint failed: {exc}")

    if last_error:
        print(f"[placement_planner] Ark layout planning skipped: {last_error}")
    return None


def _build_layout_plan_prompt(
    input_payload: Dict[str, Any],
    default_layout_plan: Dict[str, Any],
    geometry_meta: Dict[str, Any],
    style_profile: Dict[str, float],
) -> str:
    return (
        "请根据输入任务、风格和几何信息，输出桌面布局规划 JSON。\n"
        "要求：\n"
        "1. 只输出一个合法 JSON 对象；\n"
        "2. 不要输出最终 position/rotation/scale；\n"
        "3. 必须输出 scene_intent 和 object_plan；\n"
        "4. object_plan 中每个对象必须包含 object_id/region/anchor/facing/near/avoid/priority；\n"
        "5. region 只能从这些值里选：back_left, back_center, back_right, center_left, center, center_right, front_left, front_center, front_right；\n"
        "6. facing 只能从这些值里选：user, left, right, none；\n"
        "7. near/avoid 里只能引用输入中已有的 object_id；\n"
        "8. priority 用 1-5 的整数，1 表示最重要、应尽量少移动；\n"
        "9. 请让布局先满足真实使用习惯，再体现 style_tags；\n\n"
        "输出模板示例：\n"
        "{\n"
        '  "scene_intent": {"layout_style": "minimal_clean", "density": "airy", "focus_region": "back_center"},\n'
        '  "object_plan": [\n'
        '    {"object_id": "obj_001", "region": "front_left", "anchor": "desk_surface", "facing": "user", "near": [], "avoid": ["obj_003"], "priority": 2}\n'
        "  ]\n"
        "}\n\n"
        f"输入任务：\n{json.dumps(input_payload, ensure_ascii=False, indent=2)}\n\n"
        f"风格参数：\n{json.dumps(style_profile, ensure_ascii=False, indent=2)}\n\n"
        f"几何信息：\n{json.dumps(geometry_meta, ensure_ascii=False, indent=2)}\n\n"
        f"默认布局规划：\n{json.dumps(default_layout_plan, ensure_ascii=False, indent=2)}"
    )


def _post_json(
    url: str,
    payload: Dict[str, Any],
    headers: Dict[str, str],
    timeout_seconds: int,
) -> Dict[str, Any]:
    request = urllib.request.Request(
        url=url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        insecure_ssl_context = ssl._create_unverified_context()
        with urllib.request.urlopen(request, timeout=timeout_seconds, context=insecure_ssl_context) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"HTTP {exc.code}: {error_body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Network error: {exc}") from exc


def _extract_message_content(response_payload: Dict[str, Any]) -> str:
    choices = response_payload.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    content = message.get("content", "")
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
        return "\n".join(parts)
    return str(content)


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    text = text.strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def _merge_and_validate_layout_plan(
    default_layout_plan: Dict[str, Any],
    ai_layout_plan: Optional[Dict[str, Any]],
    input_payload: Dict[str, Any],
    verbose: bool = False,
) -> Dict[str, Any]:
    plan_candidate = ai_layout_plan or {}
    if "layout_plan" in plan_candidate and isinstance(plan_candidate["layout_plan"], dict):
        plan_candidate = plan_candidate["layout_plan"]

    merged = deepcopy(default_layout_plan)
    valid_ids = {model["object_id"] for model in input_payload["models"]}
    default_by_id = {item["object_id"]: item for item in merged["object_plan"]}

    scene_intent = plan_candidate.get("scene_intent")
    if isinstance(scene_intent, dict):
        merged["scene_intent"].update(
            {
                key: str(value)
                for key, value in scene_intent.items()
                if key in {"layout_style", "density", "focus_region"} and str(value).strip()
            }
        )

    ai_object_plan = plan_candidate.get("object_plan")
    if not isinstance(ai_object_plan, list):
        _log(verbose, "No valid AI object_plan found, keep default layout plan")
        return merged

    for item in ai_object_plan:
        if not isinstance(item, dict):
            continue
        object_id = str(item.get("object_id", "")).strip()
        if object_id not in valid_ids or object_id not in default_by_id:
            continue

        current = default_by_id[object_id]
        region = str(item.get("region", current["region"])).strip().lower()
        if region in VALID_REGIONS:
            current["region"] = region

        anchor = str(item.get("anchor", current["anchor"])).strip().lower()
        if anchor in {"desk_surface", "surface"}:
            current["anchor"] = "desk_surface"

        facing = str(item.get("facing", current["facing"])).strip().lower()
        if facing in VALID_FACING:
            current["facing"] = facing

        try:
            priority = int(item.get("priority", current["priority"]))
            current["priority"] = max(1, min(5, priority))
        except (TypeError, ValueError):
            pass

        for relation_key in ("near", "avoid"):
            relation_value = item.get(relation_key, current[relation_key])
            if isinstance(relation_value, list):
                current[relation_key] = [
                    str(value)
                    for value in relation_value
                    if str(value) in valid_ids and str(value) != object_id
                ]

        _log(
            verbose,
            (
                f"Layout plan {object_id}: region={current['region']}, facing={current['facing']}, "
                f"priority={current['priority']}, near={current['near']}, avoid={current['avoid']}"
            ),
        )

    return merged


def _merge_and_validate_output(
    heuristic_output: Dict[str, Any],
    input_payload: Dict[str, Any],
    geometry_meta: Dict[str, Any],
    style_profile: Dict[str, float],
    layout_plan: Dict[str, Any],
    verbose: bool = False,
) -> Dict[str, Any]:
    base_by_id = {
        placement["object_id"]: deepcopy(placement)
        for placement in heuristic_output.get("placements", [])
    }
    _log(verbose, "Validate solved placements from layout plan")

    model_by_id = {model["object_id"]: model for model in input_payload["models"]}
    background_geometry = geometry_meta.get("background") or {}
    surface_y = _estimate_surface_y(background_geometry)
    usable_x, usable_z = _estimate_usable_surface_ranges(background_geometry)
    size_by_id: Dict[str, List[float]] = {}

    for object_id, placement in base_by_id.items():
        model_info = model_by_id[object_id]
        obj_geometry = geometry_meta["objects"].get(object_id) or {}
        corrected_scale = _compute_scale_from_geometry(model_info["label"], obj_geometry, style_profile, placement["scale"])
        placement["scale"] = _round_number(corrected_scale)
        size_cm = _scaled_dimensions_cm(obj_geometry, corrected_scale)
        size_by_id[object_id] = size_cm
        placement["position"][1] = _round_number(surface_y + size_cm[1] / 2.0)
        placement["position"][0] = _round_number(
            _clamp(placement["position"][0], usable_x[0] + size_cm[0] / 2.0, usable_x[1] - size_cm[0] / 2.0)
        )
        placement["position"][2] = _round_number(
            _clamp(placement["position"][2], usable_z[0] + size_cm[2] / 2.0, usable_z[1] - size_cm[2] / 2.0)
        )
        placement["move_range_cm"] = _compute_move_range(
            center=placement["position"],
            size_cm=size_cm,
            usable_x=usable_x,
            surface_y=surface_y,
        )
        _log(
            verbose,
            (
                f"Validated {object_id}: scale={placement['scale']}, "
                f"position={placement['position']}, move_range={placement['move_range_cm']}"
            ),
        )

    _resolve_desktop_overlaps(
        list(base_by_id.values()),
        size_by_id,
        model_by_id,
        layout_plan,
        usable_x,
        usable_z,
        verbose=verbose,
    )
    _enforce_semantic_rotations(
        list(base_by_id.values()),
        model_by_id,
        geometry_meta["objects"],
        layout_plan,
        verbose=verbose,
    )
    for object_id, placement in base_by_id.items():
        size_cm = size_by_id[object_id]
        placement["position"][1] = _round_number(surface_y + size_cm[1] / 2.0)
        placement["move_range_cm"] = _compute_move_range(
            center=placement["position"],
            size_cm=size_cm,
            usable_x=usable_x,
            surface_y=surface_y,
        )

    final_placements = [base_by_id[placement["object_id"]] for placement in heuristic_output["placements"]]
    return {
        "task_id": heuristic_output["task_id"],
        "background_url": heuristic_output["background_url"],
        "placements": final_placements,
    }


def _sanitize_vector(value: Any, fallback: List[float], length: int) -> List[float]:
    if not isinstance(value, list) or len(value) != length:
        return fallback
    cleaned = []
    for item, fb in zip(value, fallback):
        cleaned.append(_sanitize_number(item, fb))
    return cleaned


def _sanitize_number(value: Any, fallback: float) -> float:
    try:
        number = float(value)
        if math.isfinite(number):
            return _round_number(number)
    except (TypeError, ValueError):
        pass
    return _round_number(fallback)


def _sanitize_move_range(
    value: Any,
    fallback: Dict[str, float],
    position: List[float],
) -> Dict[str, float]:
    if not isinstance(value, dict):
        return fallback

    sanitized = {
        "x_min": _sanitize_number(value.get("x_min"), fallback["x_min"]),
        "x_max": _sanitize_number(value.get("x_max"), fallback["x_max"]),
        "y_min": _sanitize_number(value.get("y_min"), fallback["y_min"]),
        "y_max": _sanitize_number(value.get("y_max"), fallback["y_max"]),
    }

    if sanitized["x_min"] > sanitized["x_max"]:
        sanitized["x_min"], sanitized["x_max"] = sanitized["x_max"], sanitized["x_min"]
    if sanitized["y_min"] > sanitized["y_max"]:
        sanitized["y_min"], sanitized["y_max"] = sanitized["y_max"], sanitized["y_min"]

    sanitized["y_min"] = min(sanitized["y_min"], position[1])
    sanitized["y_max"] = max(sanitized["y_max"], position[1])
    return sanitized


def _round_number(value: float) -> float:
    return round(float(value), 3)


def _coerce_local_path(url_or_path: str) -> Optional[Path]:
    if not url_or_path:
        return None
    candidate = Path(url_or_path)
    if candidate.exists():
        return candidate
    return None


def _read_glb_geometry(glb_path: Path, label: str = "", verbose: bool = False) -> Optional[Dict[str, Any]]:
    if glb_path.suffix.lower() != ".glb" or not glb_path.exists():
        return None

    trimesh_geometry = _read_glb_geometry_with_trimesh(glb_path, label=label, verbose=verbose)
    if trimesh_geometry is not None:
        return trimesh_geometry

    try:
        gltf_json, bin_chunk = _load_glb_chunks(glb_path)
        mesh_bounds = _extract_mesh_bounds(gltf_json, bin_chunk)
        if not mesh_bounds:
            return None
        min_v, max_v = mesh_bounds
        size_cm = [(max_v[i] - min_v[i]) * 100.0 for i in range(3)]
        center_cm = [((max_v[i] + min_v[i]) / 2.0) * 100.0 for i in range(3)]
        return {
            "path": str(glb_path),
            "bbox_cm": {
                "min": [_round_number(v * 100.0) for v in min_v],
                "max": [_round_number(v * 100.0) for v in max_v],
                "size": [_round_number(v) for v in size_cm],
                "center": [_round_number(v) for v in center_cm],
            },
        }
    except Exception as exc:  # noqa: BLE001
        _log(verbose, f"Failed to parse GLB {glb_path}: {exc}")
        return None


def _read_glb_geometry_with_trimesh(glb_path: Path, label: str = "", verbose: bool = False) -> Optional[Dict[str, Any]]:
    if trimesh is None:
        return None

    try:
        scene = trimesh.load(glb_path, force="scene")
        meshes = [g for g in scene.dump(concatenate=False) if isinstance(g, trimesh.Trimesh)]
        if not meshes:
            return None
        mesh = trimesh.util.concatenate(meshes)

        base_rotation_deg = [0.0, 0.0, 0.0]
        posed_mesh = mesh.copy()
        if label in {"laptop", "keyboard", "book", "notebook", "mouse", "cup", "mug"}:
            posed_mesh, base_rotation_deg = _apply_stable_pose_y_up(mesh, verbose=verbose)

        bounds = getattr(posed_mesh, "bounds", None)
        extents = getattr(posed_mesh, "extents", None)
        if bounds is None or extents is None:
            return None

        min_v = [float(value) * 100.0 for value in bounds[0]]
        max_v = [float(value) * 100.0 for value in bounds[1]]
        size_cm = [float(value) * 100.0 for value in extents]
        center_cm = [(min_v[i] + max_v[i]) / 2.0 for i in range(3)]
        return {
            "path": str(glb_path),
            "bbox_cm": {
                "min": [_round_number(v) for v in min_v],
                "max": [_round_number(v) for v in max_v],
                "size": [_round_number(v) for v in size_cm],
                "center": [_round_number(v) for v in center_cm],
            },
            "base_rotation_deg": [_round_number(v) for v in base_rotation_deg],
        }
    except Exception as exc:  # noqa: BLE001
        _log(verbose, f"Trimesh geometry parse failed for {glb_path}: {exc}")
        return None


def _load_glb_chunks(glb_path: Path) -> Tuple[Dict[str, Any], bytes]:
    data = glb_path.read_bytes()
    if len(data) < 20:
        raise ValueError("GLB file too small")

    magic, version, length = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67:
        raise ValueError("Invalid GLB magic")
    if version != 2:
        raise ValueError(f"Unsupported GLB version: {version}")
    if length > len(data):
        raise ValueError("GLB length is larger than file size")

    offset = 12
    gltf_json = None
    bin_chunk = b""

    while offset + 8 <= len(data):
        chunk_length, chunk_type = struct.unpack_from("<II", data, offset)
        offset += 8
        chunk_data = data[offset:offset + chunk_length]
        offset += chunk_length

        if chunk_type == 0x4E4F534A:
            gltf_json = json.loads(chunk_data.decode("utf-8"))
        elif chunk_type == 0x004E4942:
            bin_chunk = chunk_data

    if gltf_json is None:
        raise ValueError("Missing JSON chunk")
    return gltf_json, bin_chunk


def _apply_stable_pose_y_up(mesh: Any, verbose: bool = False) -> Tuple[Any, List[float]]:
    if trimesh is None:
        return mesh.copy(), [0.0, 0.0, 0.0]

    try:
        transforms, probabilities = mesh.compute_stable_poses(n_samples=8, sigma=0.0)
        if len(transforms) == 0:
            return mesh.copy(), [0.0, 0.0, 0.0]

        pose = transforms[0].copy()
        pose[:3, 3] = 0.0
        y_up_pose = trimesh.transformations.euler_matrix(math.radians(-90.0), 0.0, 0.0, "sxyz") @ pose
        euler_rad = trimesh.transformations.euler_from_matrix(y_up_pose, "sxyz")
        euler_deg = [math.degrees(value) for value in euler_rad]

        posed_mesh = mesh.copy()
        posed_mesh.apply_transform(y_up_pose)
        _log(
            verbose,
            f"Stable pose selected, probability={float(probabilities[0]):.4f}, rotation_deg={[round(v, 3) for v in euler_deg]}",
        )
        return posed_mesh, euler_deg
    except Exception as exc:  # noqa: BLE001
        _log(verbose, f"Stable pose failed: {exc}")
        return mesh.copy(), [0.0, 0.0, 0.0]


def _extract_mesh_bounds(gltf_json: Dict[str, Any], bin_chunk: bytes) -> Optional[Tuple[List[float], List[float]]]:
    meshes = gltf_json.get("meshes", [])
    accessors = gltf_json.get("accessors", [])
    buffer_views = gltf_json.get("bufferViews", [])

    global_min = [float("inf"), float("inf"), float("inf")]
    global_max = [float("-inf"), float("-inf"), float("-inf")]
    found = False

    for mesh in meshes:
        for primitive in mesh.get("primitives", []):
            position_accessor_index = primitive.get("attributes", {}).get("POSITION")
            if position_accessor_index is None:
                continue

            accessor = accessors[position_accessor_index]
            min_v = accessor.get("min")
            max_v = accessor.get("max")
            if min_v is None or max_v is None:
                min_v, max_v = _compute_accessor_min_max(accessor, buffer_views, bin_chunk)
            if min_v is None or max_v is None:
                continue

            for i in range(3):
                global_min[i] = min(global_min[i], float(min_v[i]))
                global_max[i] = max(global_max[i], float(max_v[i]))
            found = True

    if not found:
        return None
    return global_min, global_max


def _compute_accessor_min_max(
    accessor: Dict[str, Any],
    buffer_views: List[Dict[str, Any]],
    bin_chunk: bytes,
) -> Tuple[Optional[List[float]], Optional[List[float]]]:
    if accessor.get("type") != "VEC3":
        return None, None

    component_type = accessor.get("componentType")
    if component_type != 5126:
        return None, None

    buffer_view_index = accessor.get("bufferView")
    if buffer_view_index is None:
        return None, None

    buffer_view = buffer_views[buffer_view_index]
    count = accessor.get("count", 0)
    byte_offset = buffer_view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    byte_stride = buffer_view.get("byteStride", 12)
    if byte_stride == 0:
        byte_stride = 12

    min_v = [float("inf"), float("inf"), float("inf")]
    max_v = [float("-inf"), float("-inf"), float("-inf")]

    for idx in range(count):
        start = byte_offset + idx * byte_stride
        end = start + 12
        if end > len(bin_chunk):
            break
        x, y, z = struct.unpack_from("<fff", bin_chunk, start)
        values = (x, y, z)
        for i in range(3):
            min_v[i] = min(min_v[i], values[i])
            max_v[i] = max(max_v[i], values[i])

    if any(not math.isfinite(v) for v in min_v + max_v):
        return None, None
    return min_v, max_v


def _estimate_surface_y(background_geometry: Dict[str, Any]) -> float:
    bbox = background_geometry.get("bbox_cm") or {}
    max_v = bbox.get("max") or []
    if len(max_v) >= 2:
        return _round_number(max_v[1])
    size = bbox.get("size") or [160.0, 75.0, 80.0]
    if len(size) < 2:
        return 75.0
    return _round_number(size[1] / 2.0)


def _estimate_usable_surface_ranges(background_geometry: Dict[str, Any]) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    bbox = background_geometry.get("bbox_cm") or {}
    size = bbox.get("size") or [160.0, 75.0, 80.0]
    min_v = bbox.get("min") or [-size[0] / 2.0, 0.0, -size[2] / 2.0]
    max_v = bbox.get("max") or [size[0] / 2.0, size[1], size[2] / 2.0]

    width_x = size[0] if len(size) > 0 else 160.0
    depth_z = size[2] if len(size) > 2 else 80.0
    margin_x = max(6.0, width_x * 0.06)
    margin_z = max(5.0, depth_z * 0.08)
    return (
        (min_v[0] + margin_x, max_v[0] - margin_x),
        (min_v[2] + margin_z, max_v[2] - margin_z),
    )


def _compute_scale_from_geometry(
    label: str,
    obj_geometry: Dict[str, Any],
    style_profile: Dict[str, float],
    preferred_scale: Optional[float] = None,
) -> float:
    source_size = ((obj_geometry.get("bbox_cm") or {}).get("size")) or [30.0, 10.0, 20.0]
    geometry_candidates = []
    for axis_name, target_value in TARGET_DIM_RULES.get(label, []):
        source_value = source_size[AXIS_INDEX[axis_name]]
        if source_value and source_value > 1e-6:
            geometry_candidates.append(target_value / source_value)

    source_max_dim = max(source_size) if source_size else 0.0
    fallback_max_dim = TARGET_MAX_DIM_CM.get(label)
    if source_max_dim > 1e-6 and fallback_max_dim:
        geometry_candidates.append(fallback_max_dim / source_max_dim)

    if not geometry_candidates:
        return _round_number(preferred_scale or 1.0)

    geometry_scale = min(geometry_candidates) * style_profile["object_scale_bias"]
    if preferred_scale is None:
        final_scale = geometry_scale
    else:
        final_scale = geometry_scale * 0.75 + preferred_scale * 0.25
    return _round_number(_clamp(final_scale, 0.18, 3.0))


def _scaled_dimensions_cm(obj_geometry: Dict[str, Any], scale: float) -> List[float]:
    source_size = ((obj_geometry.get("bbox_cm") or {}).get("size")) or [30.0, 10.0, 20.0]
    return [_round_number(max(value * scale, 0.1)) for value in source_size[:3]]


def _compute_move_range(
    center: List[float],
    size_cm: List[float],
    usable_x: Tuple[float, float],
    surface_y: float,
) -> Dict[str, float]:
    half_width = size_cm[0] / 2.0
    x_min = max(usable_x[0] + half_width, center[0] - max(6.0, size_cm[0] * 0.35))
    x_max = min(usable_x[1] - half_width, center[0] + max(6.0, size_cm[0] * 0.35))

    y_half = size_cm[1] / 2.0
    y_min = max(surface_y + y_half, center[1] - max(2.0, size_cm[1] * 0.15))
    y_max = center[1] + max(2.0, size_cm[1] * 0.15)
    return {
        "x_min": _round_number(x_min),
        "x_max": _round_number(x_max),
        "y_min": _round_number(y_min),
        "y_max": _round_number(y_max),
    }


def _apply_layout_plan_positions(
    placements: List[Dict[str, Any]],
    size_by_id: Dict[str, List[float]],
    model_by_id: Dict[str, Dict[str, Any]],
    layout_plan: Dict[str, Any],
    usable_x: Tuple[float, float],
    usable_z: Tuple[float, float],
    style_profile: Dict[str, float],
    verbose: bool = False,
) -> None:
    if not placements:
        return

    center_x = (usable_x[0] + usable_x[1]) / 2.0
    width_x = usable_x[1] - usable_x[0]
    depth_z = usable_z[1] - usable_z[0]
    lateral = style_profile["lateral_spread"]

    left_lane = center_x - width_x * 0.26 * lateral
    right_lane = center_x + width_x * 0.26 * lateral
    back_band = usable_z[0] + depth_z * 0.18
    middle_band = usable_z[0] + depth_z * 0.48
    front_band = usable_z[1] - depth_z * 0.16
    region_points = {
        "back_left": (left_lane, back_band),
        "back_center": (center_x, back_band),
        "back_right": (right_lane, back_band),
        "center_left": (left_lane, middle_band),
        "center": (center_x, middle_band),
        "center_right": (right_lane, middle_band),
        "front_left": (left_lane, front_band),
        "front_center": (center_x, front_band),
        "front_right": (right_lane, front_band),
    }
    plan_by_id = {
        item["object_id"]: item
        for item in layout_plan.get("object_plan", [])
        if isinstance(item, dict) and item.get("object_id")
    }

    def place(placement: Dict[str, Any], x_target: float, z_target: float) -> None:
        size_cm = size_by_id[placement["object_id"]]
        placement["position"][0] = _round_number(
            _clamp(x_target, usable_x[0] + size_cm[0] / 2.0, usable_x[1] - size_cm[0] / 2.0)
        )
        placement["position"][2] = _round_number(
            _clamp(z_target, usable_z[0] + size_cm[2] / 2.0, usable_z[1] - size_cm[2] / 2.0)
        )
        _log(
            verbose,
            f"Planned place {placement['object_id']}: x={placement['position'][0]}, z={placement['position'][2]}",
        )

    for placement in placements:
        object_id = placement["object_id"]
        plan = plan_by_id.get(object_id, {})
        region = plan.get("region", "center")
        x_target, z_target = region_points.get(region, region_points["center"])

        if plan.get("near"):
            nearest_id = next((ref_id for ref_id in plan["near"] if ref_id in plan_by_id), None)
            if nearest_id:
                ref_plan = plan_by_id.get(nearest_id, {})
                ref_region = ref_plan.get("region", region)
                ref_x, ref_z = region_points.get(ref_region, (x_target, z_target))
                x_target = x_target * 0.8 + ref_x * 0.2
                z_target = z_target * 0.8 + ref_z * 0.2

        if plan.get("avoid"):
            avoid_weight = min(2, len(plan["avoid"]))
            if "left" in region:
                x_target -= width_x * 0.04 * avoid_weight
            elif "right" in region:
                x_target += width_x * 0.04 * avoid_weight
            elif "front" in region:
                z_target += depth_z * 0.05 * avoid_weight
            elif "back" in region:
                z_target -= depth_z * 0.05 * avoid_weight

        place(placement, x_target, z_target)


def _resolve_desktop_overlaps(
    placements: List[Dict[str, Any]],
    size_by_id: Dict[str, List[float]],
    model_by_id: Dict[str, Dict[str, Any]],
    layout_plan: Dict[str, Any],
    usable_x: Tuple[float, float],
    usable_z: Tuple[float, float],
    verbose: bool = False,
) -> None:
    padding = 2.0
    plan_by_id = {
        item["object_id"]: item
        for item in layout_plan.get("object_plan", [])
        if isinstance(item, dict) and item.get("object_id")
    }
    priority = {
        "monitor": 0,
        "laptop": 1,
        "keyboard": 2,
        "mouse": 3,
        "book": 4,
        "notebook": 4,
    }
    ordered = sorted(
        placements,
        key=lambda item: (
            plan_by_id.get(item["object_id"], {}).get("priority", 5),
            priority.get(model_by_id[item["object_id"]]["label"], 10),
        ),
    )

    for _ in range(8):
        moved = False
        for index, left in enumerate(ordered):
            left_size = size_by_id[left["object_id"]]
            for right in ordered[index + 1:]:
                right_size = size_by_id[right["object_id"]]
                dx = right["position"][0] - left["position"][0]
                dz = right["position"][2] - left["position"][2]
                overlap_x = (left_size[0] + right_size[0]) / 2.0 + padding - abs(dx)
                overlap_z = (left_size[2] + right_size[2]) / 2.0 + padding - abs(dz)
                if overlap_x <= 0 or overlap_z <= 0:
                    continue

                axis_options = [("x", overlap_x), ("z", overlap_z)]
                axis_options.sort(key=lambda item: item[1])
                moved_pair = False

                for move_axis, required_overlap in axis_options:
                    signed_delta = dx if move_axis == "x" else dz
                    if abs(signed_delta) < 1e-6:
                        signed_delta = 1.0 if index % 2 == 0 else -1.0

                    lower_bound = usable_x[0] if move_axis == "x" else usable_z[0]
                    upper_bound = usable_x[1] if move_axis == "x" else usable_z[1]
                    left_half = left_size[0] / 2.0 if move_axis == "x" else left_size[2] / 2.0
                    right_half = right_size[0] / 2.0 if move_axis == "x" else right_size[2] / 2.0
                    left_value = left["position"][0] if move_axis == "x" else left["position"][2]
                    right_value = right["position"][0] if move_axis == "x" else right["position"][2]

                    left_neg_slack = max(0.0, left_value - (lower_bound + left_half))
                    left_pos_slack = max(0.0, (upper_bound - left_half) - left_value)
                    right_neg_slack = max(0.0, right_value - (lower_bound + right_half))
                    right_pos_slack = max(0.0, (upper_bound - right_half) - right_value)

                    push_amount = required_overlap + padding
                    if signed_delta >= 0:
                        left_capacity = left_neg_slack
                        right_capacity = right_pos_slack
                        left_direction = -1.0
                        right_direction = 1.0
                    else:
                        left_capacity = left_pos_slack
                        right_capacity = right_neg_slack
                        left_direction = 1.0
                        right_direction = -1.0

                    if left_capacity + right_capacity < push_amount - 1e-6:
                        continue

                    left_priority = plan_by_id.get(left["object_id"], {}).get("priority", 5)
                    right_priority = plan_by_id.get(right["object_id"], {}).get("priority", 5)
                    total_mobility = float(left_priority + right_priority)
                    left_share = left_priority / total_mobility
                    right_share = right_priority / total_mobility

                    left_push = min(push_amount * left_share, left_capacity)
                    right_push = min(push_amount * right_share, right_capacity)
                    if left_push + right_push < push_amount - 1e-6:
                        remaining = push_amount - (left_push + right_push)
                        extra_left = min(remaining, max(0.0, left_capacity - left_push))
                        left_push += extra_left
                        remaining -= extra_left
                        right_push += min(remaining, max(0.0, right_capacity - right_push))

                    if move_axis == "x":
                        left["position"][0] = _round_number(left_value + left_direction * left_push)
                        right["position"][0] = _round_number(right_value + right_direction * right_push)
                    else:
                        left["position"][2] = _round_number(left_value + left_direction * left_push)
                        right["position"][2] = _round_number(right_value + right_direction * right_push)

                    moved_pair = True
                    _log(
                        verbose,
                        (
                            f"Resolve overlap: {left['object_id']} vs {right['object_id']}, "
                            f"axis={move_axis}, left_push={round(left_push, 3)}, right_push={round(right_push, 3)}"
                        ),
                    )
                    break

                if not moved_pair:
                    continue
                moved = True
        if not moved:
            break


def _enforce_semantic_rotations(
    placements: List[Dict[str, Any]],
    model_by_id: Dict[str, Dict[str, Any]],
    geometry_by_id: Dict[str, Dict[str, Any]],
    layout_plan: Dict[str, Any],
    verbose: bool = False,
) -> None:
    flat_labels = {"laptop", "keyboard", "mouse", "book", "notebook", "cup", "mug"}
    upright_labels = {"monitor", "screen"}
    plan_by_id = {
        item["object_id"]: item
        for item in layout_plan.get("object_plan", [])
        if isinstance(item, dict) and item.get("object_id")
    }

    for placement in placements:
        object_id = placement["object_id"]
        label = model_by_id[object_id]["label"]
        geometry = geometry_by_id.get(object_id) or {}
        base_rotation = geometry.get("base_rotation_deg", [0.0, 0.0, 0.0])
        facing = plan_by_id.get(object_id, {}).get("facing", "user")
        semantic_y = _facing_to_yaw_deg(facing)
        if label in flat_labels:
            placement["rotation"] = _compose_rotation_deg(base_rotation, [0.0, semantic_y, 0.0])
            _log(verbose, f"Enforce flat stable rotation for {placement['object_id']}: {placement['rotation']}")
        elif label in upright_labels:
            placement["rotation"] = _compose_rotation_deg(base_rotation, [0.0, semantic_y, 0.0])
            _log(verbose, f"Enforce upright rotation for {placement['object_id']}: {placement['rotation']}")


def _clamp(value: float, lower: float, upper: float) -> float:
    if lower > upper:
        lower, upper = upper, lower
    return max(lower, min(upper, value))


def _compose_rotation_deg(base_rotation: List[float], extra_rotation: List[float]) -> List[float]:
    if trimesh is None:
        return [_round_number(v) for v in base_rotation]

    base_matrix = trimesh.transformations.euler_matrix(
        math.radians(base_rotation[0]),
        math.radians(base_rotation[1]),
        math.radians(base_rotation[2]),
        "sxyz",
    )
    extra_matrix = trimesh.transformations.euler_matrix(
        math.radians(extra_rotation[0]),
        math.radians(extra_rotation[1]),
        math.radians(extra_rotation[2]),
        "sxyz",
    )
    combined = extra_matrix @ base_matrix
    euler_rad = trimesh.transformations.euler_from_matrix(combined, "sxyz")
    return [_round_number(math.degrees(value)) for value in euler_rad]


def _facing_to_yaw_deg(facing: str) -> float:
    normalized = str(facing).strip().lower()
    if normalized == "left":
        return -28.0
    if normalized == "right":
        return 28.0
    return 0.0


def _log(verbose: bool, message: str) -> None:
    if verbose:
        print(f"[placement_planner] {message}")


def _build_style_profile(style_tags: List[str]) -> Dict[str, float]:
    profile = {
        "object_scale_bias": 1.0,
        "lateral_spread": 1.0,
        "depth_spread": 1.0,
        "rotation_bias": 1.0,
        "height_bias": 0.0,
    }

    for tag in style_tags:
        token = str(tag).strip().lower()
        if any(word in token for word in ["minimal", "simple", "airy", "light"]):
            profile["object_scale_bias"] *= 0.94
            profile["lateral_spread"] *= 1.12
            profile["depth_spread"] *= 1.08
            profile["rotation_bias"] *= 0.9
        if any(word in token for word in ["clean", "neat", "tidy", "organized"]):
            profile["object_scale_bias"] *= 0.98
            profile["lateral_spread"] *= 1.05
            profile["rotation_bias"] *= 0.92
            profile["height_bias"] += 0.5
        if any(word in token for word in ["dense", "busy", "cozy", "compact"]):
            profile["object_scale_bias"] *= 1.03
            profile["lateral_spread"] *= 0.9
            profile["depth_spread"] *= 0.92
            profile["rotation_bias"] *= 1.08
        if any(word in token for word in ["showcase", "display", "hero", "focus"]):
            profile["object_scale_bias"] *= 1.05
            profile["lateral_spread"] *= 1.08
            profile["rotation_bias"] *= 1.12
        if any(word in token for word in ["casual", "natural", "random"]):
            profile["rotation_bias"] *= 1.15
        if any(word in token for word in ["symmetry", "symmetric", "balanced"]):
            profile["rotation_bias"] *= 0.85
            profile["lateral_spread"] *= 1.03

    for key in ("object_scale_bias", "lateral_spread", "depth_spread", "rotation_bias"):
        profile[key] = _round_number(_clamp(profile[key], 0.75, 1.35))
    profile["height_bias"] = _round_number(_clamp(profile["height_bias"], -3.0, 3.0))
    return profile
