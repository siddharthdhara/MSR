from scripts.real_detector_vs_oracle import clip_box, iou, resize_boxes, xywh_to_xyxy


def test_xywh_conversion_and_iou():
    assert xywh_to_xyxy([10, 20, 30, 40]) == [10.0, 20.0, 40.0, 60.0]
    assert iou([10, 20, 40, 60], [10, 20, 40, 60]) == 1.0


def test_resize_and_clip_preserve_box_geometry():
    boxes = resize_boxes([[10, 20, 40, 60]], (100, 200), (200, 400))
    assert boxes == [[20.0, 40.0, 80.0, 120.0]]
    assert clip_box([-5, 2, 250, 500], (200, 400)) == [0.0, 2.0, 200.0, 400.0]
