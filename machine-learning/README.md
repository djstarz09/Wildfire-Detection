# Notebook guide

Open `Wildfire_Detection.ipynb`. It supports:
1. D-Fire YOLO annotation structure (`data/images` and `data/labels`).
2. Optional folder structure (`fire/`, `no_fire/`) by changing `DATA_MODE`.

Official D-Fire repository and download information: https://github.com/gaia-solutions-on-demand/DFireDataset
The dataset has >21k images and YOLO-format annotations; check original source terms/attribution, particularly images contributed by third parties. The notebook treats any fire bounding box as image-level `fire`; smoke-only examples are currently assigned to `no_fire` only if no fire box exists. This is a simplifying binary task, not smoke detection.
