"""Offline screen-space person counts for clips without reliable calibration."""
from __future__ import annotations

import math
import os
from pathlib import Path


def analyze_screen(path, start_s=0, duration_s=30, progress=None, *, imgsz=960):
    """Return sampled person-box counts only. No track, team or metric inference."""
    import cv2

    src = Path(path)
    if not src.is_file() or src.suffix.lower() not in {".mp4", ".avi", ".mov", ".m4v", ".mkv"}:
        raise ValueError("请提供已导入的本地录像。")
    weights = Path("yolo11n.pt")
    if not weights.is_file() or weights.stat().st_size == 0:
        raise FileNotFoundError("未找到本地检测模型，请用项目启动程序重新打开。")
    start, span = float(start_s), float(duration_s)
    if not (math.isfinite(start) and math.isfinite(span) and start >= 0 and span > 0):
        raise ValueError("请检查片段起止时间。")
    if not isinstance(imgsz, int) or not 320 <= imgsz <= 1280:
        raise ValueError("检测分辨率应在 320 至 1280 像素之间。")
    span = min(span, 30.)
    cap = cv2.VideoCapture(str(src))
    try:
        if not cap.isOpened():
            raise ValueError("无法打开这段录像。")
        fps, frames = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not (math.isfinite(fps) and fps > 0 and math.isfinite(frames) and frames >= 1):
            raise ValueError("录像帧率或长度不可用，无法抽帧。")
        frames = int(frames)
        stop = min(start + span, frames / fps)
        if stop <= start:
            raise ValueError("开始时间已超过录像长度。")
        targets = []
        for i in range(60):
            sec = start + i / 2
            if sec >= stop:
                break
            idx = math.ceil(sec * fps - 1e-7)
            if idx < frames and idx / fps < stop and (not targets or targets[-1] != idx):
                targets.append(idx)
        if not targets:
            raise ValueError("片段过短，未覆盖有效帧。")
        if progress:
            progress(0.0)
        # Use the installed package with a local weight file, no auto-install.
        os.environ["YOLO_OFFLINE"] = "true"
        os.environ["YOLO_AUTOINSTALL"] = "false"
        from ultralytics import YOLO
        model = YOLO(str(weights))
        rows = []
        for i, idx in enumerate(targets):
            value = None
            points = []
            try:
                pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
                if 0 <= idx - pos <= 30:
                    ready = all(cap.grab() for _ in range(idx - pos))
                else:
                    ready = cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                valid, image = cap.read() if ready else (False, None)
            except (cv2.error, ValueError, OverflowError):
                valid, image = False, None
            if valid and image is not None and image.size:
                result = model.predict(
                    image, device="cpu", classes=[0], imgsz=imgsz,
                    conf=.30, iou=.50, verbose=False, save=False, show=False,
                )[0]
                if result.boxes is not None:
                    value = int(len(result.boxes))
                    # Screen-space foot anchors; no invented team or identity.
                    height, width = image.shape[:2]
                    for x1,y1,x2,y2 in result.boxes.xyxy.cpu().tolist():
                        points.append([round((x1+x2)*350.0/width,2),round(y2*350.0/height,2)])
            rows.append({"t": round(idx / fps, 3), "frame": idx, "count": value, "points": points})
            if progress:
                progress((i + 1) / len(targets))
        return {
            "source": "screen", "start_s": start, "duration_s": round(stop - start, 4),
            "samples_per_second": 2, "imgsz": imgsz, "confidence": .30,
            "rows": rows, "missing": sum(item["count"] is None for item in rows),
            "note": "仅计画面中的人物框，可能包含场边人员。空值表示读取失败；不推断队伍、距离或整体阵型。",
        }
    finally:
        cap.release()
