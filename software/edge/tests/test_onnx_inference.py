import numpy as np

from software.edge.inference.onnx_inference import (
    NEU_DET_CLASSES,
    NEU_TO_CONTRACT_ALIAS,
    decode_yolo_output,
)
from software.edge.main import build_parser


def test_decode_raw_yolo_output_applies_nms_and_alias():
    # Shape [1, 4 + 6, 3] (NEU-DET 6 classes, 640x640 input -> 1280x800 frame)
    raw = np.zeros((1, 10, 3), dtype=np.float32)
    # Candidate 0: high-confidence scratches (class 5) at center (320, 320), size 100x80
    raw[0, 0:4, 0] = [320.0, 320.0, 100.0, 80.0]
    raw[0, 4 + 5, 0] = 0.88
    # Candidate 1: overlapping lower-confidence scratch (suppressed by NMS)
    raw[0, 0:4, 1] = [322.0, 318.0, 98.0, 82.0]
    raw[0, 4 + 5, 1] = 0.65
    # Candidate 2: below threshold
    raw[0, 0:4, 2] = [100.0, 100.0, 40.0, 40.0]
    raw[0, 4 + 0, 2] = 0.12

    boxes = decode_yolo_output(
        raw,
        frame_size=(1280, 800),
        input_size=(640, 640),
        class_names=NEU_DET_CLASSES,
        conf_threshold=0.25,
        iou_threshold=0.45,
        class_alias=NEU_TO_CONTRACT_ALIAS,
    )
    assert len(boxes) == 1
    assert boxes[0].class_name == "scratch"
    assert abs(boxes[0].confidence - 0.88) < 1e-3
    assert boxes[0].bbox == [540.0, 350.0, 740.0, 450.0]


def test_decode_nms_embedded_yolo_output():
    # Shape [1, 2, 6]: [x1, y1, x2, y2, conf, cls_id]
    raw = np.array(
        [[[32.0, 64.0, 96.0, 128.0, 0.91, 1.0], [0.0, 0.0, 10.0, 10.0, 0.10, 0.0]]],
        dtype=np.float32,
    )
    boxes = decode_yolo_output(
        raw,
        frame_size=(640, 640),
        input_size=(640, 640),
        class_names=("burr", "flash", "crack", "scratch"),
        conf_threshold=0.25,
    )
    assert len(boxes) == 1
    assert boxes[0].class_name == "flash"
    assert boxes[0].bbox == [32.0, 64.0, 96.0, 128.0]


def test_cli_parses_onnx_engine_flags():
    args = build_parser().parse_args([
        "--mock-hardware",
        "--mock-camera",
        "--use-onnx-engine",
        "--onnx-model", "runs/detect/train/weights/best.onnx",
        "--onnx-conf", "0.35",
    ])
    assert args.use_onnx_engine is True
    assert args.onnx_model == "runs/detect/train/weights/best.onnx"
    assert args.onnx_conf == 0.35
