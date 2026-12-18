"""Shared helpers, theme, and constants used across the Streamlit pages."""

from __future__ import annotations

import base64
import json
from html import escape
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from futsal_analytics import TacticalBoard

# ---------------------------------------------------------------------------
# Visual constants
# ---------------------------------------------------------------------------

DEFAULT_BOARD_W = 700
DEFAULT_BOARD_H = 350

TEAM_COLOR_HEX = {
    0: "#38dfa4",
    1: "#ffb260",
    -1: "#9daea8",
}
TEAM_LABEL = {0: "甲队", 1: "乙队", -1: "裁判"}
ACCENT = "#38dfa4"


CUSTOM_CSS = """
<style>
section.main > div.block-container {
    padding-top: 1.5rem;
    padding-bottom: 4rem;
    max-width: 1400px;
}

.fa-hero {
    display: flex;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 1rem;
    margin-bottom: 0.25rem;
}
.fa-hero h1 {
    font-size: clamp(1.65rem, 3vw, 2.15rem);
    font-weight: 800;
    letter-spacing: -0.02em;
    margin: 0;
    background: linear-gradient(90deg, #38dfa4 0%, #88efd0 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.fa-hero span.tag {
    font-size: 0.8rem;
    letter-spacing: 0.04em;
    color: #a4beb4;
    border: 1px solid #365347;
    padding: 0.2rem 0.55rem;
    border-radius: 4px;
}
.fa-meta {
    color: #a4beb4;
    font-size: 0.85rem;
    margin-top: -0.1rem;
    margin-bottom: 1.25rem;
}

div[data-testid="stMetric"] {
    background: rgba(17, 40, 32, 0.8);
    border: 1px solid #234335;
    border-radius: 10px;
    padding: 14px 18px;
}
div[data-testid="stMetricLabel"] {
    color: #a4beb4 !important;
    font-size: 0.78rem;
    letter-spacing: 0.08em;
}
div[data-testid="stMetricValue"] {
    color: #e9fff6 !important;
    font-size: 1.7rem;
    font-weight: 700;
}

section[data-testid="stSidebar"] .fa-brand {
    border-bottom: 1px solid #234335;
    padding-bottom: 1rem;
    margin-bottom: 1rem;
}
section[data-testid="stSidebar"] .fa-brand h1 {
    font-size: 1.4rem;
    font-weight: 800;
    margin: 0;
    background: linear-gradient(90deg, #38dfa4 0%, #88efd0 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
section[data-testid="stSidebar"] .fa-brand p {
    color: #a4beb4;
    font-size: 0.8rem;
    margin: 0.15rem 0 0;
    letter-spacing: 0.04em;
}

.fa-status {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    font-size: 0.85rem;
    padding: 4px 0;
}
.fa-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    flex-shrink: 0;
}
.fa-dot.ok    { background: #38dfa4; box-shadow: 0 0 8px #38dfa460; }
.fa-dot.miss  { background: #365347; }
.fa-status .name { color: #dcefe7; font-weight: 500; }
.fa-status .meta { color: #9daea8; margin-left: auto; font-size: 0.75rem; }

button[data-baseweb="tab"] {
    font-weight: 600;
    letter-spacing: 0.02em;
    padding: 8px 18px !important;
}

.fa-step {
    background: rgba(17, 40, 32, 0.7);
    border: 1px solid #234335;
    border-radius: 10px;
    padding: 16px 18px;
    height: 100%;
}
.fa-step .num {
    display: inline-block;
    background: #38dfa4;
    color: #071710;
    font-weight: 800;
    width: 24px;
    height: 24px;
    border-radius: 50%;
    text-align: center;
    line-height: 24px;
    margin-bottom: 8px;
}
.fa-step h4 { margin: 0 0 6px 0; color: #e9fff6; font-size: 1rem; }
.fa-step p  { margin: 0; color: #a4beb4; font-size: 0.85rem; }
</style>
"""


PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif", color="#e7ece8", size=12),
    margin=dict(l=20, r=20, t=40, b=20),
)


def inject_css() -> None:
    """Inject the shared CSS rules into the current page."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_sidebar_brand() -> None:
    """Render the sidebar brand block (logo + subtitle) used by every page."""
    st.sidebar.markdown(
        '<div class="fa-brand"><h1>绿茵智析</h1>'
        '<p>五人制足球 · 比赛复盘</p></div>',
        unsafe_allow_html=True,
    )


def styled_plot(fig: go.Figure, **extra) -> go.Figure:
    """Apply the shared Plotly defaults; *extra* overrides any default key."""
    layout = {**PLOTLY_LAYOUT, **extra}
    fig.update_layout(**layout)
    fig.update_xaxes(gridcolor="#234335", zerolinecolor="#234335")
    fig.update_yaxes(gridcolor="#234335", zerolinecolor="#234335")
    return fig


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def load_positions(path_str: str, mtime: float) -> Tuple[List[dict], int]:
    """Read a JSONL position log, skipping any malformed lines.

    Returns ``(records, n_skipped)``. Survives partial / interleaved writes
    from a crashed or duplicate analyser process \u2014 bad lines are dropped
    rather than crashing the whole viewer.
    """
    del mtime
    path = Path(path_str)
    if not path.exists():
        return [], 0
    records: List[dict] = []
    skipped = 0
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fp:
            for line in fp:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    skipped += 1
    except OSError:
        return [], skipped
    return records, skipped


@st.cache_data(show_spinner=False)
def load_kpis(path_str: str, mtime: float) -> Optional[pd.DataFrame]:
    """Read a KPI CSV, tolerating partial / corrupt rows."""
    del mtime
    path = Path(path_str)
    if not path.exists():
        return None
    try:
        return pd.read_csv(path, on_bad_lines="skip", engine="python")
    except (pd.errors.EmptyDataError, OSError):
        return None
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def pitch_background_png(board_w: int, board_h: int) -> str:
    board = TacticalBoard(board_w, board_h)
    img = board.draw_state([], None)
    _, buf = cv2.imencode(".png", img)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def file_mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


# ---------------------------------------------------------------------------
# Roster + per-player aggregation
# ---------------------------------------------------------------------------
#
# A roster maps every recognised track ID onto a "real" player slot, so
# per-player KPIs aggregate across all fragments of the same physical player
# instead of treating each track ID as a separate player.
#
# Schema of ``out/roster.json``::
#
#     {
#       "teams": {
#         "0": {"label": "Home", "players": [{"id": "h_1", "name": "Player A", "number": 7}, ...]},
#         "1": {"label": "Away", "players": [...]}
#       },
#       "assignments": { "42": "h_1", "17": "h_3", ... }   # track_id -> player_id
#     }
#
# All keys/values are strings so the file is robust to JSON round-tripping.

ROSTER_FILENAME = "roster.json"


def load_roster(path: Path) -> Optional[dict]:
    """Load a roster JSON file. Returns None if the file is missing or invalid."""
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as fp:
            data = json.load(fp)
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    data.setdefault("teams", {})
    data.setdefault("assignments", {})
    return data


def save_roster(path: Path, roster: dict) -> None:
    """Atomically write a roster JSON to *path*."""
    import os

    path.parent.mkdir(parents=True, exist_ok=True)
    import tempfile

    if _is_link(path) or _is_link(path.parent):
        raise OSError("不支持链接目录或链接文件")
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent,
        suffix=".tmp", delete=False
    ) as fp:
        tmp = Path(fp.name)
        json.dump(roster, fp, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def player_label(roster: dict, player_id: str) -> str:
    """Return a 'Name #number' display label for a roster player_id."""
    for team_data in roster.get("teams", {}).values():
        for p in team_data.get("players", []):
            if p.get("id") == player_id:
                name = p.get("name", player_id)
                num = p.get("number")
                return f"{name} #{num}" if num is not None else name
    return player_id


def all_players(roster: dict) -> List[Tuple[str, str, int]]:
    """Flatten roster into a [(player_id, display_label, team_int)] list."""
    out: List[Tuple[str, str, int]] = []
    for team_str, team_data in roster.get("teams", {}).items():
        try:
            team_int = int(team_str)
        except ValueError:
            team_int = -1
        for p in team_data.get("players", []):
            pid = p.get("id")
            if not pid:
                continue
            num = p.get("number")
            label = f"{p.get('name', pid)}" + (f" #{num}" if num is not None else "")
            out.append((pid, label, team_int))
    return out


def suggest_track_merges(
    positions: List[dict],
    *,
    max_gap_seconds: float = 3.0,
    max_distance_m: float = 8.0,
    pitch_width_m: float = 40.0,
    pitch_height_m: float = 20.0,
    board_w: int = DEFAULT_BOARD_W,
    board_h: int = DEFAULT_BOARD_H,
    min_track_frames: int = 10,
) -> List[Tuple[int, int, float]]:
    """Propose pairs of tracks that are probably the same physical player.

    Heuristic (no appearance features, no extra deps):

    1. Compute first/last frame, first/last position, team for each track.
    2. For every pair (A, B) with A ending before B starts and a gap less
       than ``max_gap_seconds``: if same team AND the metric distance from
       ``last_pos(A)`` to ``first_pos(B)`` is below ``max_distance_m``,
       emit a merge suggestion.

    Returns ``[(track_a_id, track_b_id, score)]`` sorted by ``score`` (lower
    score is a more confident merge). ``score`` combines temporal gap +
    spatial distance.
    """
    if not positions:
        return []

    # Index per track
    tracks: dict[int, dict] = {}
    for rec in positions:
        frame = rec["frame"]
        t = rec.get("t", 0.0)
        for p in rec.get("players", []):
            pid = int(p["id"])
            entry = tracks.setdefault(pid, {
                "first_frame": frame, "last_frame": frame,
                "first_t": t, "last_t": t,
                "first_pos": (p["x"], p["y"]),
                "last_pos": (p["x"], p["y"]),
                "team": p.get("team", -1),
                "count": 0,
            })
            entry["last_frame"] = frame
            entry["last_t"] = t
            entry["last_pos"] = (p["x"], p["y"])
            entry["count"] += 1

    # Filter out tiny fragments — they're noise either way
    real_ids = [tid for tid, e in tracks.items() if e["count"] >= min_track_frames]
    real_ids.sort(key=lambda tid: tracks[tid]["first_frame"])

    m_per_px_x = pitch_width_m / board_w
    m_per_px_y = pitch_height_m / board_h

    suggestions: List[Tuple[int, int, float]] = []
    for a in real_ids:
        ea = tracks[a]
        for b in real_ids:
            if a == b:
                continue
            eb = tracks[b]
            # B must start strictly after A ends
            gap_t = eb["first_t"] - ea["last_t"]
            if gap_t <= 0 or gap_t > max_gap_seconds:
                continue
            # Same team (treat -1 as "unknown / could match either")
            if ea["team"] >= 0 and eb["team"] >= 0 and ea["team"] != eb["team"]:
                continue
            # Spatial proximity in metres
            dx_m = (eb["first_pos"][0] - ea["last_pos"][0]) * m_per_px_x
            dy_m = (eb["first_pos"][1] - ea["last_pos"][1]) * m_per_px_y
            dist_m = (dx_m * dx_m + dy_m * dy_m) ** 0.5
            if dist_m > max_distance_m:
                continue
            # Score: lower = more confident. Equal weight to time and distance.
            score = gap_t / max_gap_seconds + dist_m / max_distance_m
            suggestions.append((a, b, score))

    suggestions.sort(key=lambda s: s[2])
    return suggestions


def apply_roster_to_kpis(kpis_df: pd.DataFrame, roster: Optional[dict]) -> pd.DataFrame:
    """Aggregate per-track KPIs into per-player KPIs using the roster's assignments.

    Returns a new DataFrame indexed by ``player_id`` with the same KPI columns
    summed (or maxed, for top_speed). Unassigned tracks are grouped under
    the player id ``"_unassigned"``.
    """
    if kpis_df is None or kpis_df.empty:
        return pd.DataFrame()

    df = kpis_df.copy()
    assignments = (roster or {}).get("assignments", {}) or {}
    df["player_id"] = df["track_id"].astype(str).map(assignments).fillna("_unassigned")

    grouped = df.groupby("player_id").agg(
        team=("team", "first"),
        distance_m=("distance_m", "sum"),
        top_speed_ms=("top_speed_ms", "max"),
        sprint_count=("sprint_count", "sum"),
        possession_s=("possession_s", "sum"),
        duel_s=("duel_s", "sum"),
        seen_s=("seen_s", "sum"),
        track_count=("track_id", "nunique"),
    ).reset_index()

    if roster is not None:
        grouped["display"] = grouped["player_id"].apply(
            lambda pid: "Unassigned tracks" if pid == "_unassigned" else player_label(roster, pid)
        )
    else:
        grouped["display"] = grouped["player_id"]

    # Round to match the per-track CSV columns
    for col in ("distance_m", "possession_s", "duel_s", "seen_s"):
        grouped[col] = grouped[col].round(2)
    grouped["top_speed_ms"] = grouped["top_speed_ms"].round(2)

    return grouped


def positions_to_dataframe(positions: List[dict]) -> pd.DataFrame:
    rows = []
    for rec in positions:
        for p in rec.get("players", []):
            rows.append(
                {
                    "frame": rec["frame"],
                    "t": rec["t"],
                    "id": p["id"],
                    "team": p["team"],
                    "x": p["x"],
                    "y": p["y"],
                }
            )
    if not rows:
        return pd.DataFrame(columns=["frame", "t", "id", "team", "x", "y"])
    return pd.DataFrame(rows)


def frame_to_players(
    record: dict,
) -> Tuple[List[Tuple[int, np.ndarray, int]], Optional[np.ndarray]]:
    players = [
        (int(p["id"]), np.array([p["x"], p["y"]]), int(p["team"]))
        for p in record.get("players", [])
    ]
    ball = None
    if record.get("ball") is not None:
        b = record["ball"]
        ball = np.array([b["x"], b["y"]])
    return players, ball


# ---------------------------------------------------------------------------
# Sidebar — output directory + file-status badges (shared across pages)
# ---------------------------------------------------------------------------


def _is_link(path: Path) -> bool:
    """Reject symlinks, directory junctions and other Windows reparse points."""
    try:
        return path.is_symlink() or bool(getattr(path.lstat(), "st_file_attributes", 0) & 0x400)
    except FileNotFoundError:
        return False
    except OSError:
        return True


def available_runs() -> dict[str, str]:
    """Enumerate only local run directories containing regular metadata."""
    from datetime import datetime

    root = Path("runs")
    if _is_link(root) or not root.is_dir():
        return {}
    items = {}
    for directory in sorted(root.iterdir(), key=lambda p: p.name, reverse=True):
        try:
            if _is_link(directory) or not directory.is_dir():
                continue
            if directory.resolve().parent != root.resolve():
                continue
            meta = directory / "meta.json"
            if not meta.is_file() or meta.stat().st_size > 1024 * 1024:
                continue
            if any(_is_link(child) for child in directory.iterdir()):
                continue
            info = json.loads(meta.read_text(encoding="utf-8-sig"))
            if not isinstance(info, dict):
                continue
            title = " ".join(str(info.get("title") or "未命名比赛").split())[:60]
            try:
                stamp = datetime.strptime(directory.name[:15], "%Y%m%d_%H%M%S").strftime("%m月%d日 %H:%M:%S")
            except ValueError:
                stamp = directory.name
            items[directory.as_posix()] = f"{title} · {stamp}"
        except (OSError, ValueError, RuntimeError):
            continue
    return items


def output_dir_picker(default: str = "out") -> Path:
    """Select one of the saved local runs. An arbitrary path is never accepted."""
    entries = available_runs()
    if not entries:
        st.info("还没有比赛，请先到「导入视频」添加一场比赛。")
        st.stop()
    options = list(entries)
    active = str(st.session_state.get("active_run") or default).replace(chr(92), "/")
    selected = st.sidebar.selectbox(
        "选择比赛", options, format_func=entries.get,
        index=options.index(active) if active in entries else 0,
    )
    if selected not in entries:
        st.warning("未找到这场比赛，请重新选择。")
        st.stop()
    st.session_state["active_run"] = selected
    out_dir = Path(selected)
    items = [
        ("画面统计", "screen_counts.json"),
        ("球员轨迹", "positions.jsonl"),
        ("个人统计", "kpis.csv"),
        ("场地标定", "cal.npy"),
        ("战术板录像", "board.mp4"),
        ("标注录像", "camera.mp4"),
    ]
    present = [(label, out_dir / name) for label, name in items
               if (out_dir / name).is_file() and not _is_link(out_dir / name)]
    if present:
        st.sidebar.markdown("###### 本条记录已保存")
        for label, path in present:
            _status_badge(label, path)
    return out_dir


def _status_badge(label: str, path: Path) -> None:
    ok = path.is_file() and not _is_link(path) and path.stat().st_size > 0
    status = "已有" if ok else "暂无"
    mark = "ok" if ok else "miss"
    st.sidebar.markdown(
        f'<div class="fa-status"><span class="fa-dot {mark}"></span>'
        f'<span class="name">{escape(label)}</span><span class="meta">{status}</span></div>',
        unsafe_allow_html=True,
    )
