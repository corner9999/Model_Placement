import json
from pathlib import Path

from placement_planner import generate_scene_layout


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "input_model"


TEST_INPUT = {
    "task_id": "task_001",
    "style_tags": ["minimal", "clean"],
    "budget_tier": "medium",
    "background_model_url": str(MODEL_DIR / "desk.glb"),
    "models": [
        {
            "object_id": "obj_001",
            "label": "laptop",
            "model_url": str(MODEL_DIR / "laptop.glb"),
        },
        {
            "object_id": "obj_002",
            "label": "monitor",
            "model_url": str(MODEL_DIR / "monitor.glb"),
        },
        {
            "object_id": "obj_003",
            "label": "keyboard",
            "model_url": str(MODEL_DIR / "keyboard.glb"),
        },
        {
            "object_id": "obj_004",
            "label": "book",
            "model_url": str(MODEL_DIR / "book.glb"),
        },
    ],
}


def main() -> None:
    api_key = "ark-9a0782b6-836a-4ceb-a79e-e4ac7b5374c6-49095"
    result = generate_scene_layout(api_key=api_key, input_payload=TEST_INPUT)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
