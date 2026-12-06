
import json
from pathlib import Path

pilot_dir = (
    Path(__file__).resolve().parents[1]
    / "runs"
    / "optical_flow_pilot_20261130T073740Z"
)

report_path = pilot_dir / "pilot_report.json"

with open(report_path, "r", encoding="utf-8") as f:
    report = json.load(f)


def search_fields(obj, path=""):
    if isinstance(obj, dict):
        for key, value in obj.items():
            current = f"{path}.{key}" if path else key

            if any(word in key.lower() for word in [
                "velocity",
                "speed",
                "location",
                "rotation",
                "transform",
                "control",
                "frame_id",
                "timestamp"
            ]):
                print(f"{current}: {value}")

            search_fields(value, current)

    elif isinstance(obj, list):
        for index, item in enumerate(obj):
            search_fields(item, f"{path}[{index}]")


search_fields(report)
