"""局部画面轨迹：只在一段未切换镜头的画面内做短时关联，结合球衣与足球候选，短轨迹编号不代表身份。"""
import math
import os
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def _motion(previous, current):
    """Optical flow + robust similarity fit in 700x350 screen coordinates."""
    if previous is None:
        return np.eye(2, 3)
    delta = cv2.absdiff(previous, current)
    err = float(np.mean(delta))
    if err > 29:
        return None
    corners = cv2.goodFeaturesToTrack(previous, 110, .008, 6)
    if corners is not None and len(corners) >= 8:
        dst, ok, loss = cv2.calcOpticalFlowPyrLK(previous, current, corners, None,
                                               winSize=(17, 17), maxLevel=3)
        if dst is not None:
            mask = ((ok == 1) & (loss < 20)).ravel()
            if mask.sum() >= 8:
                mat, keep = cv2.estimateAffinePartial2D(
                    corners[mask] * 2, dst[mask] * 2, method=cv2.RANSAC,
                    ransacReprojThreshold=3.5, maxIters=120)
                if mat is not None and keep.sum() >= max(6, mask.sum() * .42):
                    if (np.linalg.norm(mat[:, 2]) > 65 or
                            not .91 < np.linalg.norm(mat[:, 0]) < 1.10):
                        return None
                    return mat
    # Unreliable motion estimate plus a discontinuity: end all active tracks.
    return None if err > 11 or np.mean(delta > 32) > .12 else np.eye(2, 3)


def _boxes(model, image, size):
    result = model.predict(image, classes=[0, 32], device='cpu', imgsz=size,
                           conf=.055, iou=.50, verbose=False, save=False, show=False)[0]
    h, w = image.shape[:2]
    items = []
    if result.boxes is None:
        return np.empty((0, 8)), 0, []
    raw = result.boxes.data.cpu().tolist()
    balls = [[(x1+x2)*350/w, (y1+y2)*175/h, (x2-x1)*700/w, (y2-y1)*350/h, score]
             for x1,y1,x2,y2,score,cls in raw if int(cls)==32]
    raw = [box for box in raw if int(box[5])==0 and box[4]>=.13]
    # Counts retain the existing 0.30 confidence cut; no interpolation or track filtering.
    count = sum(item[4] >= .30 for item in raw)
    for x1, y1, x2, y2, score, _ in raw:
        width, height = x2 - x1, y2 - y1
        if min(width, height) < 3:
            continue
        # The torso colour helps keep nearest-neighbour swaps down in crossings.
        torso = image[int(y1+.22*height):int(y1+.54*height),
                      int(x1+.21*width):int(x1+.79*width)]
        if torso.size:
            colour = torso[::2, ::2].mean(axis=(0, 1))
            items.append([(x1+x2)*350/w, y2*350/h, width*700/w, height*350/h,
                          score, *colour])
    return np.asarray(items, dtype=float).reshape(-1, 8), count, balls


class _Track:
    def __init__(self, i, box):
        self.last = i
        self.xy = box[:2]
        self.size = box[2:4]
        self.colour = box[5:]
        self.vel = np.zeros(2)
        self.hits = [(i, box[:2], box[4])]

    def predict(self, mat):
        self.xy = mat[:, :2] @ self.xy + mat[:, 2] + self.vel

    def accept(self, i, box):
        self.vel += .48 * (box[:2] - self.xy) / (i - self.last)
        self.xy = box[:2]
        self.size = .68 * self.size + .32 * box[2:4]
        self.colour = .76 * self.colour + .24 * box[5:]
        self.last = i
        self.hits.append((i, self.xy, box[4]))


def _match(active, boxes, i):
    """One-to-one, reject large jumps even if there is a single candidate."""
    if not active or not len(boxes):
        return set()
    centers = np.array([a.xy for a in active])[:, None, :]
    sizes = np.array([a.size for a in active])[:, None, :]
    colours = np.array([a.colour for a in active])[:, None, :]
    skipped = np.array([i - a.last - 1 for a in active])[:, None]
    errors = np.linalg.norm(boxes[:, :2] - centers, axis=2)
    gate = np.clip(4.0 + sizes[:, :, 1] * .42 + skipped * 1.9, 6, 29)
    colour = np.abs(colours - boxes[:, 5:]).mean(axis=2) / 116
    scale = np.abs(np.log(boxes[:, 3] / sizes[:, :, 1]))
    cost = (errors / gate + .39 * colour + .34 * scale +
            .045 * skipped - .12 * boxes[:, 4])
    cost[(errors > gate) | (scale > .86) | (colour > 1.12) | (cost >= 1.05)] = 1e4
    used = set()
    for a, b in zip(*linear_sum_assignment(cost)):
        if cost[a, b] < 1.05:
            active[a].accept(i, boxes[b])
            used.add(b)
    return used


def _finish(tracks, rows, stats, max_missing):
    identifier = 0
    for track in tracks:
        hits = track.hits
        if len(hits) < 3 or max(p[2] for p in hits) < .30:
            continue
        frames = np.array([p[0] for p in hits])
        xy = np.array([p[1] for p in hits])
        identifier += 1
        # Only bounded internal gaps between real hits; never extrapolate.
        assert np.max(np.diff(frames)) - 1 <= max_missing
        series = np.arange(frames[0], frames[-1] + 1)
        t = [rows[j][0] for j in series]
        sampled = np.asarray([rows[j][0] for j in frames])
        values = np.stack([np.interp(t, sampled, z) for z in xy.T], axis=1)
        padded = np.pad(values, ((2, 2), (0, 0)), mode="edge")
        smooth = (padded[:-4] + 4*padded[1:-3] + 6*padded[2:-2] +
                  4*padded[3:-1] + padded[4:]) / 16
        for n, (x, y) in zip(series, smooth.tolist()):
            rows[n][2].append([identifier, 2, round(x, 2), round(y, 2)])
        stats['observed'] += len(hits)
        stats['interpolated'] += len(series) - len(hits)
    stats['tracks'] = identifier
    stats['frames'] = len(rows)
    stats['empty_frames'] = sum(not row[2] for row in rows)
    stats['points'] = stats['observed'] + stats['interpolated']


def generate(path, start_s=0, duration_s=30, progress=None, *, imgsz=960):
    """每个解码帧一条记录；秒数相对原片零点，坐标是画面比例，不是场地米数。"""
    src = Path(path)
    if not src.is_file() or src.is_symlink() or src.suffix.lower() not in {
            ".mp4", ".avi", ".mov", ".m4v", ".mkv"}:
        raise ValueError("请选用已导入的本地视频。")
    weights = Path("yolo11n.pt")
    if not weights.is_file() or not weights.stat().st_size:
        raise FileNotFoundError("找不到本机检测模型，请用绿茵智析启动脚本打开。")
    start, duration = float(start_s), float(duration_s)
    if not (math.isfinite(start) and start >= 0 and math.isfinite(duration) and duration > 0):
        raise ValueError("请检查起始时间和片段长度。")
    if not isinstance(imgsz, int) or not 320 <= imgsz <= 1280:
        raise ValueError("请使用 320 至 1280 的检测分辨率。")
    cap = cv2.VideoCapture(str(src))
    try:
        fps, count = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not (cap.isOpened() and 0 < fps <= 240 and math.isfinite(count) and count > 0):
            raise ValueError("无法读取帧率或时长。")
        stop = min(start + min(30., duration), count / fps)
        begin = math.ceil(start * fps - 1e-7)
        end = min(int(count), math.ceil(stop * fps - 1e-7))
        if end <= begin:
            raise ValueError("选取的时间内没有可用帧。")
        if begin and not cap.set(cv2.CAP_PROP_POS_FRAMES, begin):
            raise ValueError("无法定位到选取的开始时间。")
        os.environ["YOLO_OFFLINE"] = "true"
        os.environ["YOLO_AUTOINSTALL"] = "false"
        from ultralytics import YOLO
        if progress:
            progress(0.)
        from kit_groups import KitGroups
        from ball_finder import BallFinder
        groups, finder = KitGroups(), BallFinder()
        model = YOLO(str(weights))
        tracks, active, rows, counts = [], [], [], []
        prev = None
        max_missing = max(0, min(10, int(fps * .20) - 1))
        stats = dict(detections=0, observed=0, interpolated=0, cuts=[],
                     max_missing=max_missing, imgsz=imgsz, count_conf=.30, read_failures=0)
        for idx in range(begin, end):
            ok, image = cap.read()
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not (math.isfinite(t) and start <= t < stop and abs(t - idx/fps) < .15
                    and (not rows or t > rows[-1][0])):
                t = idx / fps
            if rows and t <= rows[-1][0]:
                t = rows[-1][0] + .0001
            i = len(rows)
            if not ok or image is None:
                # No position or count can be inferred across a broken frame.
                groups.add(None, [])
                finder.add(None, [], [])
                counts.append(None)
                rows.append([round(t, 6), idx, [], None])
                stats['read_failures'] += 1
                active, prev = [], None
                if idx + 1 < end and not cap.set(cv2.CAP_PROP_POS_FRAMES, idx + 1):
                    raise ValueError(f"第 {idx+1} 帧后无法继续读取，请换一段或转换视频格式。")
                continue
            gray = cv2.cvtColor(cv2.resize(image, (350, 175)), cv2.COLOR_BGR2GRAY)
            mat = _motion(prev, gray)
            prev = gray
            if mat is None:
                active = []
                stats['cuts'].append(idx)
            else:
                active = [a for a in active if i - a.last <= max_missing + 1
                          and t - rows[a.last][0] <= max(.201, 1.5/fps)]
                for a in active:
                    a.predict(mat)
            boxes, count_now, candidates = _boxes(model, image, imgsz)
            groups.add(image, boxes)
            finder.add(image, boxes, candidates)
            counts.append(count_now)
            stats['detections'] += len(boxes)
            used = _match(active, boxes, i)
            for k, box in enumerate(boxes):
                if k not in used:
                    tr = _Track(i, box)
                    active.append(tr)
                    tracks.append(tr)
            rows.append([round(t, 6), idx, [], None])
            if progress and (i + 1) % max(1, (end-begin)//100) == 0:
                progress(.98 * (i+1)/(end-begin))
        if all(c is None for c in counts):
            raise ValueError("片段没有可读取的画面，未生成轨迹。")
        _finish(tracks, rows, stats, max_missing)
        kits = groups.finish(rows)
        ball = finder.finish(rows, stats['cuts'])
        if progress:
            progress(1.)
        return {'version': 1, 'start_s': start, 'duration_s': stop-start, 'fps': fps,
                'rows': rows, 'counts': counts, 'stats': stats, 'kits': kits, 'ball': ball}
    finally:
        cap.release()
