
from pathlib import Path
import numpy as np

PILOT_DIR = (
    Path(__file__).resolve().parents[1]
    / "runs"
    / "optical_flow_pilot_20261130T073740Z"
)

WIDTH = 1280
HEIGHT = 720

files = sorted(PILOT_DIR.glob("*.flow.f32"))

print(f"Found {len(files)} flow files")

for file in files:
    flow = np.fromfile(file, dtype="<f4")

    expected_values = HEIGHT * WIDTH * 2

    if flow.size != expected_values:
        print(f"\nINVALID SIZE: {file.name}")
        print("Expected:", expected_values)
        print("Actual:", flow.size)
        continue

    flow = flow.reshape(HEIGHT, WIDTH, 2)

    vx = flow[:, :, 0]
    vy = flow[:, :, 1]

    print("\n" + "=" * 65)
    print(file.name)

    for name, component in [("vx", vx), ("vy", vy)]:
        print(f"\n{name}:")
        print("Min:", np.min(component))
        print("Max:", np.max(component))
        print("Mean:", np.mean(component))
        print("Std:", np.std(component))
        print("Unique values:", np.unique(component).size)

    magnitude = np.sqrt(vx**2 + vy**2)

    print("\nFlow magnitude:")
    print("Mean:", np.mean(magnitude))
    print("Maximum:", np.max(magnitude))
