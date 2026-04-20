import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import trimesh
from trimesh.transformations import euler_matrix, translation_matrix

from placement_planner import generate_scene_layout


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_JSON = BASE_DIR / "demo_task.json"
DEFAULT_OUTPUT_JSON = BASE_DIR / "demo_output.json"
DEFAULT_SCENE_EXPORT = BASE_DIR / "demo_preview_scene.glb"


def load_task_json(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return _resolve_local_model_paths(payload, path.parent)


def _resolve_local_model_paths(payload: dict, base_dir: Path) -> dict:
    resolved = deepcopy(payload)

    background = resolved.get("background_model_url", "")
    if background and not str(background).startswith(("http://", "https://")):
        resolved["background_model_url"] = str((base_dir / background).resolve())

    for model in resolved.get("models", []):
        model_url = model.get("model_url", "")
        if model_url and not str(model_url).startswith(("http://", "https://")):
            model["model_url"] = str((base_dir / model_url).resolve())
    return resolved


def save_output_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[viewer_test] Output JSON written to: {path}")


def build_layout_scene(layout_payload: dict) -> trimesh.Scene:
    scene = trimesh.Scene()
    scene.add_geometry(trimesh.creation.axis(axis_length=0.25, origin_size=0.01))

    background_url = layout_payload.get("background_url", "")
    if background_url:
        background_path = Path(background_url)
        if background_path.exists():
            print(f"[viewer_test] Loading background: {background_path}")
            _add_model_to_scene(
                scene=scene,
                model_path=background_path,
                node_prefix="background",
                position_cm=[0.0, 0.0, 0.0],
                rotation_deg=[0.0, 0.0, 0.0],
                scale=1.0,
                center_before_place=False,
            )

    for placement in layout_payload.get("placements", []):
        model_path = Path(placement["model_url"])
        print(
            "[viewer_test] Add object:",
            placement["object_id"],
            "path=",
            model_path,
            "position=",
            placement["position"],
            "rotation=",
            placement["rotation"],
            "scale=",
            placement["scale"],
        )
        _add_model_to_scene(
            scene=scene,
            model_path=model_path,
            node_prefix=placement["object_id"],
            position_cm=placement["position"],
            rotation_deg=placement["rotation"],
            scale=float(placement["scale"]),
            center_before_place=True,
        )

    return scene


def display_layout_scene(scene: trimesh.Scene, export_path: Path) -> None:
    if not _can_open_viewer_window():
        print("[viewer_test] No available display detected, skip windowed viewer")
        export_preview_scene(scene, export_path)
        print(f"[viewer_test] Fallback preview scene exported to: {export_path}")
        return

    print("[viewer_test] Opening interactive 3D viewer window...")
    try:
        scene.show()
    except Exception as exc:  # noqa: BLE001
        print(f"[viewer_test] Viewer window failed: {exc}")
        export_preview_scene(scene, export_path)
        print(f"[viewer_test] Fallback preview scene exported to: {export_path}")


def export_preview_scene(scene: trimesh.Scene, export_path: Path) -> None:
    export_path.write_bytes(scene.export(file_type="glb"))


def _can_open_viewer_window() -> bool:
    try:
        import pyglet

        display = pyglet.canvas.get_display()
        screens = display.get_screens()
        return len(screens) > 0
    except Exception as exc:  # noqa: BLE001
        print(f"[viewer_test] Display probe failed: {exc}")
        return False


def _add_model_to_scene(
    scene: trimesh.Scene,
    model_path: Path,
    node_prefix: str,
    position_cm: list[float],
    rotation_deg: list[float],
    scale: float,
    center_before_place: bool,
) -> None:
    if not model_path.exists():
        print(f"[viewer_test] Skip missing model: {model_path}")
        return

    loaded = trimesh.load(model_path, force="scene")
    if not isinstance(loaded, trimesh.Scene):
        loaded = trimesh.Scene(loaded)

    transform = _build_transform(
        model_path=model_path,
        position_cm=position_cm,
        rotation_deg=rotation_deg,
        scale=scale,
        center_before_place=center_before_place,
    )
    loaded.apply_transform(transform)

    for index, geom in enumerate(loaded.dump(concatenate=False)):
        scene.add_geometry(geom.copy(), node_name=f"{node_prefix}_{index}")


def _build_transform(
    model_path: Path,
    position_cm: list[float],
    rotation_deg: list[float],
    scale: float,
    center_before_place: bool,
) -> np.ndarray:
    radians = np.radians(np.array(rotation_deg, dtype=float))
    rotation_matrix = euler_matrix(radians[0], radians[1], radians[2], "sxyz")

    scale_matrix = np.eye(4)
    scale_matrix[0, 0] = scale
    scale_matrix[1, 1] = scale
    scale_matrix[2, 2] = scale

    transform = rotation_matrix @ scale_matrix

    if center_before_place:
        center_cm = _compute_rotated_center_cm(model_path, rotation_deg, scale)
        transform = translation_matrix(-np.array(center_cm, dtype=float) / 100.0) @ transform

    translation_m = np.array(position_cm, dtype=float) / 100.0
    transform = translation_matrix(translation_m) @ transform
    return transform


def _compute_rotated_center_cm(model_path: Path, rotation_deg: list[float], scale: float) -> list[float]:
    loaded = trimesh.load(model_path, force="scene")
    if not isinstance(loaded, trimesh.Scene):
        loaded = trimesh.Scene(loaded)

    radians = np.radians(np.array(rotation_deg, dtype=float))
    rotation_matrix = euler_matrix(radians[0], radians[1], radians[2], "sxyz")
    scale_matrix = np.eye(4)
    scale_matrix[0, 0] = scale
    scale_matrix[1, 1] = scale
    scale_matrix[2, 2] = scale

    loaded.apply_transform(rotation_matrix @ scale_matrix)
    bounds = loaded.bounds
    center_m = (bounds[0] + bounds[1]) / 2.0
    return [float(value) * 100.0 for value in center_m]


def main() -> None:
    parser = argparse.ArgumentParser(description="Load task JSON, run planner, and optionally preview the 3D layout.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_JSON, help="Path to task input JSON")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_JSON, help="Path to save output JSON")
    parser.add_argument("--export-scene", type=Path, default=DEFAULT_SCENE_EXPORT, help="Fallback path to save merged preview GLB")
    parser.add_argument("--api-key", default="", help="Volcengine API key for AI refinement")
    parser.add_argument("--model", default="doubao-1-5-pro-32k-250115", help="Volcengine model name")
    parser.add_argument("--no-show", action="store_true", help="Only generate output JSON, do not open 3D window")
    args = parser.parse_args()

    print(f"[viewer_test] Read task JSON: {args.input}")
    task_payload = load_task_json(args.input)
    result = generate_scene_layout(
        api_key=args.api_key,
        input_payload=task_payload,
        model=args.model,
        verbose=True,
    )

    save_output_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))

    scene = build_layout_scene(result)
    if not args.no_show:
        display_layout_scene(scene, args.export_scene)
    else:
        export_preview_scene(scene, args.export_scene)
        print(f"[viewer_test] Preview scene exported to: {args.export_scene}")


if __name__ == "__main__":
    main()
