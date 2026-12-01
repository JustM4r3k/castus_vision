import json

import numpy as np
from PIL import Image

from castus_vision.inference import save_prediction_outputs


class _Array:
    def __init__(self, value):
        self.value = np.asarray(value)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.value


class _Boxes:
    xyxy = _Array([[1, 2, 8, 9]])
    cls = _Array([3])
    conf = _Array([0.875])


class _Masks:
    xy = [np.asarray([[2, 2], [7, 2], [7, 8], [2, 8]])]


class _Result:
    orig_shape = (12, 16)
    boxes = _Boxes()
    masks = _Masks()
    names = {3: "metal_other"}

    def plot(self, **kwargs):
        return np.zeros((12, 16, 3), dtype=np.uint8)


def test_prediction_outputs_include_original_coordinates_and_mask(tmp_path):
    annotated, record = save_prediction_outputs(_Result(), tmp_path)
    data = json.loads(record.read_text(encoding="utf-8"))
    assert annotated.is_file()
    assert Image.open(annotated).size == (16, 12)
    assert data["image_size"] == {"width": 16, "height": 12}
    prediction = data["predictions"][0]
    assert prediction["class_name"] == "metal_other"
    assert prediction["confidence"] == 0.875
    assert prediction["bbox_xyxy"] == [1, 2, 8, 9]
    assert (tmp_path / prediction["mask_file"]).is_file()
    assert (tmp_path / "masks.png").is_file()
    assert (tmp_path / "overlay.png").is_file()


def test_prediction_without_instances_writes_empty_structured_outputs(tmp_path):
    import json

    class EmptyResult:
        orig_shape = (12, 16)
        boxes = None
        masks = None
        names = {}

        def plot(self, **kwargs):
            return np.zeros((12, 16, 3), dtype=np.uint8)

    _, record = save_prediction_outputs(EmptyResult(), tmp_path)
    result = json.loads(record.read_text(encoding="utf-8"))
    assert result["predictions"] == []
    assert Image.open(tmp_path / "masks.png").size == (16, 12)
