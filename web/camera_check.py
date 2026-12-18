"""Conservative, bounded camera screening. Not a substitute for pitch calibration."""
from __future__ import annotations

import math
from pathlib import Path

import cv2 as cv
import numpy as np

_MAX_PAIRS = 24
_MAX_CUT_PROBES = 3
_MAX_CUT_STEPS = 7


def _read(cap, frame: int):
    # Seek distant samples; skip small gaps without converting intervening frames.
    pos = int(cap.get(cv.CAP_PROP_POS_FRAMES))
    if not (0 <= frame - pos <= 20):
        if not cap.set(cv.CAP_PROP_POS_FRAMES, frame):
            return None
    else:
        for _ in range(frame - pos):
            if not cap.grab():
                return None
    ok, image = cap.read()
    if not ok or image is None or image.size == 0:
        return None
    scale = min(1., 720. / max(image.shape[:2]))
    if scale < 1:
        image = cv.resize(image, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    hist = cv.calcHist([image], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3)
    hist = cv.normalize(hist, None, alpha=1., norm_type=cv.NORM_L1)
    return gray, hist, scale


def _estimate(a, b):
    """Robust global similarity motion; reject concentrated support, e.g. players."""
    if a.shape != b.shape or min(a.shape) < 40:
        return None, 0
    h, w = a.shape
    points = cv.goodFeaturesToTrack(a, 700, .012, max(4, min(w,h) // 65), blockSize=5)
    if points is None or len(points) < 24:
        return None, 0
    opts = dict(winSize=(25, 25), maxLevel=4)
    q, ok, error = cv.calcOpticalFlowPyrLK(a, b, points, None, **opts)
    if q is None:
        return None, 0
    back, ok2, _ = cv.calcOpticalFlowPyrLK(b, a, q, None, **opts)
    if back is None:
        return None, 0
    cycle = np.linalg.norm((back - points).reshape(-1, 2), axis=1)
    mask = (ok.ravel() > 0) & (ok2.ravel() > 0) & (cycle < 1.4) & (error.ravel() < 20)
    src, dst = points[mask].reshape(-1, 2), q[mask].reshape(-1, 2)
    if len(src) < 20:
        return None, 0
    M, inliers = cv.estimateAffinePartial2D(src, dst, method=cv.RANSAC,
                                             ransacReprojThreshold=2.8)
    if M is None or not np.isfinite(M).all():
        return None, 0
    support = src[inliers.ravel().astype(bool)] / [w, h]
    count = len(support)
    if count < 20 or count / len(src) < .45:
        return None, count
    # Require support in both axes and across cells, not one local formation.
    cells = np.floor(support * [5,4]).astype(int)
    spread = np.quantile(support, .95, axis=0) - np.quantile(support, .05, axis=0)
    if len(np.unique(cells, axis=0)) < 6 or min(spread) < .20 or max(spread) < .48:
        return None, count
    if not .60 <= math.hypot(M[0, 0], M[1, 0]) <= 1.65:
        return None, count
    return M, count


def _change(a, b):
    if a[0].shape != b[0].shape:
        return 1., 1.
    hist_dist = cv.compareHist(a[1], b[1], cv.HISTCMP_BHATTACHARYYA)
    diff = cv.absdiff(cv.resize(a[0], (80,45)), cv.resize(b[0], (80,45)))
    return float(hist_dist), float(diff.mean() / 255.)


def _cut_time(cap, start, end, a, b, fps):
    """An unmatched sampled pair is not a cut. Check the likely adjacent frames."""
    for _ in range(_MAX_CUT_STEPS):
        if end - start <= 1:
            break
        mid = (start + end) // 2
        m = _read(cap, mid)
        if m is None:
            return None
        if sum(_change(a, m)) >= sum(_change(m, b)):
            end, b = mid, m
        else:
            start, a = mid, m
    if end - start != 1:
        return None
    hd, diff = _change(a, b)
    if hd >= .47 and diff >= .14 and _estimate(a[0], b[0])[0] is None:
        return round(end / fps, 3)
    return None


def inspect_camera(path: str | Path) -> dict:
    """Only read a local file, sample at most 25 frames plus 21 cut probes."""
    rows = []
    out = dict(mode="unknown", reason="画面不足，暂不能确认镜头是否固定。", samples=rows,
               fps=None, duration_s=None, supported_pairs=0, moving_pairs=0, cut_pairs=0)
    cap = None
    try:
        src = Path(path)
        if not src.is_file():
            return out
        cap = cv.VideoCapture(str(src))
        if not cap.isOpened():
            return out
        fps = float(cap.get(cv.CAP_PROP_FPS))
        n = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(fps) or fps <= 0 or n < 2:
            return out
        out.update(fps=round(fps, 3), duration_s=round(n / fps, 3))
        if n < 5 or n / fps < .5:
            return out
        pairs = min(n-1, _MAX_PAIRS, max(4, math.ceil(n / fps * 2)))
        indices = np.linspace(0, n-1, pairs+1).round().astype(int).tolist()
        a = _read(cap, 0)
        probes = 0
        cumulative = np.eye(3)
        drift = 0.
        for start, end in zip(indices, indices[1:]):
            b = _read(cap, end)
            row = dict(t0=round(start/fps,3), t=round(end/fps,3),
                       shift_px=None, zoom_pct=None, status="uncertain", inliers=0)
            rows.append(row)
            if a is None or b is None:
                cumulative = np.eye(3)
                a = b
                continue
            M, count = _estimate(a[0], b[0])
            row["inliers"] = count
            if M is not None:
                h,w = a[0].shape
                pts = np.array([[.2,.2],[.8,.2],[.5,.5],[.2,.8],[.8,.8]]) * [w,h]
                shift = float(np.median(np.linalg.norm(pts @ M[:,:2].T + M[:,2] - pts, axis=1)))
                zoom = math.hypot(M[0,0], M[1,0]) - 1
                diag = math.hypot(w,h)
                row.update(shift_px=round(shift/a[2],2), zoom_pct=round(zoom*100,2))
                out["supported_pairs"] += 1
                cumulative = np.vstack([M,[0.,0.,1.]]) @ cumulative
                projected = pts @ cumulative[:2,:2].T + cumulative[:2,2]
                offset = float(np.median(np.linalg.norm(projected - pts, axis=1))) / diag
                drift = max(drift, offset)
                if shift/diag >= .012 or abs(zoom) >= .018:
                    row["status"] = "moving"
                    out["moving_pairs"] += 1
                elif shift/diag <= .004 and abs(zoom) <= .007:
                    row["status"] = "stable"
            else:
                cumulative = np.eye(3)
                hd, diff = _change(a, b)
                if probes < _MAX_CUT_PROBES and hd >= .47 and diff >= .14:
                    probes += 1
                    when = _cut_time(cap,start,end,a,b,fps)
                    if when is not None:
                        row.update(status="cut", cut_t=when)
                        out["cut_pairs"] += 1
            a = b
        if out["cut_pairs"]:
            out.update(mode="cuts", reason="抽样发现疑似切镜。请按镜头分段，不跨镜头连接球员轨迹。")
        elif out["moving_pairs"] >= 2 or (out["supported_pairs"] >= 3 and drift > .04):
            out.update(mode="moving", reason="背景整体位移或缩放明显，不能沿用同一组球场标定点。")
        elif (not out["moving_pairs"] and drift <= .012 and
              sum(r["status"] == "stable" for r in rows) >= max(4, math.ceil(.85 * pairs))):
            out.update(mode="fixed", reason="抽样背景较稳定。仍需确认画面包含完整球场且标定准确。")
        else:
            out.update(reason="缺少足够的稳定背景证据，请按非固定镜头谨慎复盘。")
        return out
    except (cv.error, OSError, ValueError, TypeError, OverflowError):
        out.update(mode="unknown", reason="视频或背景特征不可用，暂不能确认镜头类型。")
        return out
    finally:
        if cap is not None:
            cap.release()
