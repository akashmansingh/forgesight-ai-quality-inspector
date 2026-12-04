"""ONNX Runtime inference adapter for laptop/desktop deployment.

Supports Ultralytics YOLO ONNX exports (both raw `[1, 4+nc, N]` and
NMS-embedded `[1, N, 6]` outputs) and returns contract-compliant DetectionBox
instances.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from software.common.schemas import DEFECT_CLASS_NAMES, DetectionBox

log = logging.getLogger(__name__)

NEU_DET_CLASSES: Tuple[str, ...] = (
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
)

NEU_TO_CONTRACT_ALIAS: Dict[str, str] = {
    "crazing": "crack",
    "inclusion": "burr",
    "patches": "flash",
    "pitted_surface": "burr",
    "rolled-in_scale": "flash",
    "scratches": "scratch",
}


def decode_yolo_output(
    raw_output: np.ndarray,
    frame_size: Tuple[int, int],
    input_size: Tuple[int, int],
    class_names: Sequence[str],
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    class_alias: Optional[Dict[str, str]] = None,
) -> List[DetectionBox]:
    """Decode Ultralytics YOLO ONNX output tensor into DetectionBox objects."""
    arr = np.asarray(raw_output)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2 or arr.size == 0:
        return []

    frame_w, frame_h = frame_size
    in_w, in_h = input_size
    sx = frame_w / float(in_w)
    sy = frame_h / float(in_h)

    # Case 1: NMS-embedded export [N, 6] -> [x1, y1, x2, y2, conf, cls_id]
    if arr.shape[1] == 6 and arr.shape[0] != 4 + len(class_names):
        results: List[DetectionBox] = []
        for row in arr:
            conf = float(row[4])
            cls_id = int(row[5])
            if conf < conf_threshold or not (0 <= cls_id < len(class_names)):
                continue
            name = class_names[cls_id]
            if class_alias:
                name = class_alias.get(name, name)
            x1 = max(0.0, min(float(frame_w), float(row[0]) * sx))
            y1 = max(0.0, min(float(frame_h), float(row[1]) * sy))
            x2 = max(0.0, min(float(frame_w), float(row[2]) * sx))
            y2 = max(0.0, min(float(frame_h), float(row[3]) * sy))
            results.append(DetectionBox(class_name=name, confidence=round(conf, 4), bbox=[x1, y1, x2, y2]))
        return results

    # Case 2: Raw YOLO output [4 + nc, N] -> transpose to [N, 4 + nc]
    if arr.shape[0] == 4 + len(class_names):
        arr = arr.T
    elif arr.shape[1] != 4 + len(class_names):
        raise ValueError(
            f"Unexpected YOLO output shape {arr.shape} for {len(class_names)} classes"
        )

    scores_mat = arr[:, 4:]
    cls_ids = np.argmax(scores_mat, axis=1)
    confs = scores_mat[np.arange(len(arr)), cls_ids]
    mask = confs >= conf_threshold
    if not np.any(mask):
        return []

    filtered = arr[mask]
    cls_ids = cls_ids[mask]
    confs = confs[mask]

    boxes_xywh_nms: List[List[float]] = []
    boxes_xyxy: List[List[float]] = []
    for row in filtered:
        xc, yc, w, h = float(row[0]), float(row[1]), float(row[2]), float(row[3])
        x1 = max(0.0, min(float(frame_w), (xc - w / 2.0) * sx))
        y1 = max(0.0, min(float(frame_h), (yc - h / 2.0) * sy))
        x2 = max(0.0, min(float(frame_w), (xc + w / 2.0) * sx))
        y2 = max(0.0, min(float(frame_h), (yc + h / 2.0) * sy))
        boxes_xywh_nms.append([x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)])
        boxes_xyxy.append([x1, y1, x2, y2])

    indices = cv2.dnn.NMSBoxes(
        boxes_xywh_nms, confs.tolist(), conf_threshold, iou_threshold
    )
    if len(indices) == 0:
        return []

    detections: List[DetectionBox] = []
    for idx in np.asarray(indices).flatten():
        cls_id = int(cls_ids[idx])
        name = class_names[cls_id]
        if class_alias:
            name = class_alias.get(name, name)
        detections.append(
            DetectionBox(
                class_name=name,
                confidence=round(float(confs[idx]), 4),
                bbox=[round(v, 2) for v in boxes_xyxy[idx]],
            )
        )
    return detections


class ONNXInferenceEngine:
    """Runs exported YOLO .onnx models via onnxruntime."""

    name = "onnx"

    def __init__(
        self,
        model_path: str | Path,
        class_names: Optional[Sequence[str]] = None,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        class_alias: Optional[Dict[str, str]] = None,
        use_gpu: bool = False,
    ) -> None:
        try:
            import onnxruntime as ort  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                "onnxruntime is required for --use-onnx-engine"
            ) from exc

        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {path}")

        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if use_gpu
            else ["CPUExecutionProvider"]
        )
        self._session = ort.InferenceSession(str(path), providers=providers)
        inp = self._session.get_inputs()[0]
        self._input_name = inp.name
        self._input_h = int(inp.shape[2]) if len(inp.shape) >= 4 and isinstance(inp.shape[2], int) else 640
        self._input_w = int(inp.shape[3]) if len(inp.shape) >= 4 and isinstance(inp.shape[3], int) else 640
        self._output_name = self._session.get_outputs()[0].name

        out_shape = self._session.get_outputs()[0].shape
        if class_names is not None:
            self._class_names = tuple(class_names)
        elif len(out_shape) == 3 and isinstance(out_shape[1], int) and out_shape[1] - 4 == len(NEU_DET_CLASSES):
            self._class_names = NEU_DET_CLASSES
            if class_alias is None:
                class_alias = NEU_TO_CONTRACT_ALIAS
        else:
            self._class_names = tuple(DEFECT_CLASS_NAMES)

        self._class_alias = class_alias
        self._conf_threshold = conf_threshold
        self._iou_threshold = iou_threshold
        log.info(
            "Loaded ONNX model %s (%dx%d, classes=%s)",
            path, self._input_w, self._input_h, self._class_names,
        )

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 2:
            rgb = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self._input_w, self._input_h), interpolation=cv2.INTER_LINEAR)
        blob = resized.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[np.newaxis, ...]
        return np.ascontiguousarray(blob)

    def infer(self, frame: np.ndarray) -> List[DetectionBox]:
        h, w = frame.shape[:2]
        blob = self._preprocess(frame)
        raw_out = self._session.run([self._output_name], {self._input_name: blob})[0]
        return decode_yolo_output(
            raw_out,
            frame_size=(w, h),
            input_size=(self._input_w, self._input_h),
            class_names=self._class_names,
            conf_threshold=self._conf_threshold,
            iou_threshold=self._iou_threshold,
            class_alias=self._class_alias,
        )
