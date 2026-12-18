"""同一录像的原片、逐帧点位和人数统计。原片只通过本机 Streamlit 媒体接口读取。"""
import hashlib
import html
import json
from pathlib import Path

import streamlit as st
from streamlit import runtime
from streamlit.components.v1 import html as component
from coach_core import snapshot, check_saved


@st.cache_data(show_spinner=False, max_entries=64)
def _sha(name, size, mtime, ctime):
    with open(name, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def identity(path):
    s = path.stat()
    return _sha(str(path.resolve()), s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def _cache(src, suffix):
    root = Path("replay_cache")
    if not root.is_dir() or root.is_symlink() or root.resolve().parent != Path.cwd().resolve():
        return None
    p = root / (identity(src) + suffix)
    if p.is_file() and not p.is_symlink() and p.resolve().parent == root.resolve():
        return p
    return None


def motion_for(folder, screen=None):
    """同一记录新生成的结果优先。历史缓存必须匹配原片和片段。"""
    try:
        meta, src = snapshot(folder)
        screen = check_saved(folder) if screen is None else screen
        item = (screen or {}).get("motion")
        if not item or not item.get("kits"):
            enriched = _cache(src, ".teams.json")
            if enriched:
                candidate = json.loads(enriched.read_text("utf8"))
                same_clip = not screen or (abs(screen["start_s"]-candidate["start_s"])<=.05 and
                                           abs(screen["duration_s"]-candidate["duration_s"])<=.15)
                if same_clip and candidate.get("sha256")==identity(src):
                    item = candidate
        if not item:
            file = _cache(src, ".motion.json")
            if not file:
                return None
            item = json.loads(file.read_text("utf8"))
        if item.get("version") != 1 or item.get("sha256") != identity(src):
            return None
        rows = item.get("rows", [])
        if not rows or not all(0 <= r[0] <= meta["frames"]/meta["fps"]+.15 for r in rows):
            return None
        if any(b[0] <= a[0] for a,b in zip(rows,rows[1:])):
            return None
        if screen and (abs(screen["start_s"]-item["start_s"]) > .05 or
                       abs(screen["duration_s"]-item["duration_s"]) > .15):
            return None
        return item
    except (OSError, ValueError, TypeError, IndexError, KeyError):
        return None


def count_series(item):
    # Never count interpolated positions as new detector observations.
    vals = item.get("counts", [])
    if len(vals) != len(item["rows"]):
        return None
    return {"source":"screen", "start_s":item["start_s"], "duration_s":item["duration_s"],
            "samples_per_second":item["fps"], "missing":sum(n is None for n in vals),
            "rows":[{"t":r[0],"frame":r[1],"count":n} for r,n in zip(item["rows"],vals)]}


def analyse_motion(src, start, span, progress):
    from smooth_tracks import generate
    data = generate(src, start_s=start, duration_s=span, progress=progress)
    data["sha256"] = identity(src)
    summary = count_series(data)
    if not summary:
        raise ValueError("没有读取到该片段的逐帧检测结果。")
    summary["motion"] = data
    return summary


def media_sources(folder):
    _, src = snapshot(folder)
    if not runtime.exists():
        return []
    mgr = runtime.get_instance().media_file_mgr
    # Same media registry as st.video. Register again on every Streamlit run.
    sources = []
    for key, file, mime in [("original", src, "video/mp4"), ("compat", _cache(src, ".webm"), "video/webm")]:
        if file:
            url = mgr.add(str(file), mime, "pv-replay-"+key+"-"+folder.name)
            sources.append([url,mime])
    return sources


def original(folder, compact=False):
    """Even before analysis, give the selected import a real playable preview."""
    try:
        metadata, src = snapshot(folder)
        sources = media_sources(folder)
    except (OSError, ValueError, KeyError):
        st.warning("这条记录的原片不可读。请从最近导入中选择其他录像。")
        return
    if not sources:
        st.video(str(src))
        return
    height = 294 if compact else 398
    entries = "".join('<source src="'+html.escape(url,quote=True)+'" type="'+mime+'">' for url,mime in sources)
    component(f'''<!doctype html><html lang="zh-CN"><style>
    *{{box-sizing:border-box}}body{{margin:0;background:#081511;color:#c8eadd;font:13px system-ui}}
    video{{width:100%;height:{height-20}px;display:block;object-fit:contain;background:#030907;border-radius:12px}}
    </style><video controls playsinline preload="auto" aria-label="导入的原片">{entries}</video>
    <div role="status"></div><script>
    const v=document.querySelector("video"), msg=document.querySelector("div");
    v.onloadeddata=()=>{{if(v.currentSrc.includes(".webm"))msg.textContent="当前为兼容预览（无声）";}};
    v.onerror=()=>{{
      const other=v.querySelector('source[type="video/webm"]');
      if(other&&!v.dataset.retried){{v.dataset.retried="1";v.src=other.src;v.load();}}
      else msg.textContent="浏览器不支持这个视频格式，可下载原片在本机播放。";
    }};
    </script></html>''',height=height,scrolling=False)


def offer_original(folder):
    _, src = snapshot(folder)
    with src.open("rb") as stream:
        st.download_button("下载导入的原片",stream,file_name="比赛原片"+src.suffix,
                           mime="video/mp4" if src.suffix==".mp4" else "application/octet-stream",
                           key="raw_"+folder.name, on_click="ignore")
