# Architecture

## Data flow

`datasets/<source>/` is read-only input: COCO instance segmentation annotations, images and a source-category mapping. `castus_vision.data.import_coco` validates structure and geometry, applies the selected taxonomy by class name and marks unresolved or invalid images. `data.build` merges the imported data, groups exact/near duplicates, assigns reproducible group-aware splits and exports only supported masks to Ultralytics YOLO segmentation files.

Each output is identified by its input annotation/mapping hashes, taxonomy, split configuration and assignments. A build manifest and frozen taxonomy are saved beside `data.yaml`; the builder refuses to overwrite an existing build ID. Split manifests can pin an existing benchmark's assignments when new training sources are added.

## Training and evaluation

`configuration.py` validates user YAML. `experiments.py` uses the official Ultralytics model APIs and saves checkpoints, resolved settings, metrics, runtime versions and the exact dataset provenance. Prediction serializes masks at the source image dimensions. Independent evaluation uses the frozen test split and rejects a different class ordering. Comparison reports mark benchmark or taxonomy mismatches as incomparable.

## Important limitation

COCO supports polygon and RLE masks. Ultralytics segmentation labels use polygons, so the exporter audits the mask round trip and excludes an image when a mask cannot be represented faithfully as one polygon. Annotation review is still necessary; automated validation does not establish that all visible objects were labeled.
