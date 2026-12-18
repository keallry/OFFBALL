"""
Roster page — assign track IDs to real players.

ByteTrack assigns a fresh ID whenever a player is occluded, leaves the
frame, or is re-acquired after lighting changes, so one physical player
typically appears under several track IDs across a match. This page lets
you define each team's roster once and drag tracks onto roster slots, so
per-player KPIs aggregate across all the fragments of the same player.

The result is saved to ``<output-dir>/roster.json`` and picked up
automatically by the Viewer page.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _shared import (
    ROSTER_FILENAME,
    TEAM_LABEL,
    all_players,
    apply_roster_to_kpis,
    file_mtime,
    inject_css,
    load_kpis,
    load_positions,
    load_roster,
    output_dir_picker,
    render_sidebar_brand,
    save_roster,
    suggest_track_merges,
)

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------


st.set_page_config(
    page_title="球员名单 · 绿茵智析",
    layout="wide",
    initial_sidebar_state="auto",
)
inject_css()
# Navigation and branding are shared by app.py.

out_dir = output_dir_picker(default="out")
run_id = out_dir.as_posix()
kpis_path = out_dir / "kpis.csv"
positions_path = out_dir / "positions.jsonl"
roster_path = out_dir / ROSTER_FILENAME

kpis_df = load_kpis(str(kpis_path), file_mtime(kpis_path))
positions, _ = load_positions(str(positions_path), file_mtime(positions_path))
roster = load_roster(roster_path) or {
    "teams": {"0": {"label": TEAM_LABEL[0], "players": []},
              "1": {"label": TEAM_LABEL[1], "players": []}},
    "assignments": {},
}


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------


st.markdown(
    '<div class="fa-hero"><h1>球员名单</h1>'
    '<span class="tag">轨迹关联</span></div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="fa-meta">遮挡可能让同一名球员出现多个编号。把这些轨迹关联到同一个人，就能合并查看他的表现。</p>',
    unsafe_allow_html=True,
)

if kpis_df is None or kpis_df.empty:
    st.warning("这场比赛还没有球员统计。请先在「导入视频」中完成分析。")
    st.stop()


# ---------------------------------------------------------------------------
# Step 1 — Define rosters
# ---------------------------------------------------------------------------


st.markdown("### 1 · 录入两队球员")
st.caption("每行一人，可在姓名后添加球衣号码。例如：张明 #6、陈宇、林浩 7。")


def _parse_roster_text(text: str, team_str: str) -> list[dict]:
    out = []
    for i, raw in enumerate(text.splitlines()):
        line = raw.strip()
        if not line:
            continue
        number = None
        name = line
        # Pull out a trailing `#N` or ` N` jersey number
        for sep in ("#", " "):
            if sep in line:
                left, _, right = line.rpartition(sep)
                if right.strip().isdecimal() and len(right.strip()) <= 4 and left.strip():
                    name = left.strip()
                    number = int(right.strip())
                    break
        out.append({
            "id": f"t{team_str}_{i}_{name.replace(' ', '_').lower()}",
            "name": name,
            "number": number,
        })
    return out


def _format_roster(players: list[dict]) -> str:
    lines = []
    for p in players:
        num = p.get("number")
        lines.append(f"{p.get('name', '?')}" + (f" #{num}" if num is not None else ""))
    return "\n".join(lines)


col_a, col_b = st.columns(2, gap="large")
for col, team_str in [(col_a, "0"), (col_b, "1")]:
    with col:
        team_data = roster["teams"].setdefault(
            team_str,
            {"label": TEAM_LABEL[int(team_str)], "players": []},
        )
        team_data["label"] = st.text_input(
            f"{TEAM_LABEL[int(team_str)]}名称",
            value=team_data.get("label", TEAM_LABEL[int(team_str)]),
            key=f"roster_label_{run_id}_{team_str}", max_chars=40,
        )
        text = st.text_area(
            f"{TEAM_LABEL[int(team_str)]}球员",
            value=_format_roster(team_data.get("players", [])),
            height=220,
            key=f"roster_text_{run_id}_{team_str}", max_chars=3000,
        )
        team_data["players"] = _parse_roster_text(text, team_str)
        st.caption(f"已录入 {len(team_data['players'])} 人")


# ---------------------------------------------------------------------------
# Step 2 — Assign tracks to players
# ---------------------------------------------------------------------------


st.markdown("### 2 · 关联球员轨迹")

players_flat = all_players(roster)
unassigned = "未关联"
player_labels = {"(unassigned)": unassigned}
for pid, label, team in players_flat:
    base = f"{TEAM_LABEL.get(team, '未分队')} · {label}"
    shown = base
    n = 2
    while shown in player_labels.values():
        shown = f"{base}（{n}）"
        n += 1
    player_labels[pid] = shown
player_ids = {text: key for key, text in player_labels.items()}
player_choices = list(player_ids)
roster["assignments"] = {
    tid: pid for tid, pid in roster.get("assignments", {}).items() if pid in player_labels
}

if not players_flat:
    st.info(
        "先在上方录入至少一名球员，再关联轨迹。",
        icon=":material/info:",
    )
else:
    assignments = roster.get("assignments", {})
    track_df = kpis_df.copy()
    track_df["Team"] = track_df["team"].map(TEAM_LABEL).fillna("未分队")
    track_df["Assigned to"] = track_df["track_id"].astype(str).map(
        lambda t: player_labels.get(assignments.get(t), unassigned)
    )
    track_df = track_df.sort_values("seen_s", ascending=False).reset_index(drop=True)

    st.caption(f"共 {len(track_df)} 条轨迹，按出现时长排序。可先关联较长的轨迹。")
    longest = max(float(track_df["seen_s"].max() or 0), 0.5)
    min_seen = st.slider(
        "最短显示时长（秒）",
        min_value=0.0, max_value=longest,
        value=2.0 if longest >= 2.0 else 0.0, step=0.5,
        key=f"min_seen_{run_id}",
    )
    visible = track_df[track_df["seen_s"] >= min_seen].copy()

    edited = st.data_editor(
        visible[["track_id", "Team", "seen_s", "distance_m",
                 "top_speed_ms", "Assigned to"]],
        hide_index=True,
        width='stretch',
        height=420,
        disabled=["track_id", "Team", "seen_s", "distance_m", "top_speed_ms"],
        column_config={
            "track_id": st.column_config.NumberColumn("轨迹编号"),
            "Team": st.column_config.TextColumn("球队", width="small"),
            "seen_s": st.column_config.NumberColumn("出现时长（秒）", format="%.1f"),
            "distance_m": st.column_config.NumberColumn("跑动距离（米）", format="%.1f"),
            "top_speed_ms": st.column_config.NumberColumn("最高速度（米/秒）", format="%.2f"),
            "Assigned to": st.column_config.SelectboxColumn(
                "关联球员",
                options=player_choices,
                required=True,
            ),
        },
        key=f"roster_editor_{run_id}",
    )

    # Commit edits back into the working roster dict before saving.
    if edited is not None:
        for _, row in edited.iterrows():
            tid = str(int(row["track_id"]))
            pid = player_ids.get(row["Assigned to"], "(unassigned)")
            if pid == "(unassigned)":
                roster["assignments"].pop(tid, None)
            else:
                roster["assignments"][tid] = pid

    # Visible at-a-glance counts
    counts_cols = st.columns(3)
    n_assigned = sum(1 for v in roster["assignments"].values() if v != "(unassigned)")
    counts_cols[0].metric("轨迹总数", len(track_df))
    counts_cols[1].metric("已关联轨迹", n_assigned)
    counts_cols[2].metric("名单人数", len(players_flat))


# ---------------------------------------------------------------------------
# Step 2.5 — Auto-suggest track merges
# ---------------------------------------------------------------------------


if positions and players_flat:
    st.markdown("### 3 · 检查可能属于同一人的轨迹")
    st.caption(
        "如果两条轨迹在时间和位置上接近，可能是同一名球员。请先核对录像，再选择球员并确认合并。"
        "距离按 40 × 20 米场地估算。"
    )

    col_g1, col_g2 = st.columns(2)
    with col_g1:
        gap_s = st.slider("最大间隔（秒）", 0.5, 8.0, 3.0, 0.5,
                          help="上一条轨迹结束到下一条轨迹开始，最多相隔几秒？")
    with col_g2:
        gap_m = st.slider("最大位移（米）", 1.0, 20.0, 8.0, 1.0,
                          help="两段轨迹的结束点和起始点之间，最多相距多少米？")

    suggestions = suggest_track_merges(
        positions, max_gap_seconds=gap_s, max_distance_m=gap_m,
    )

    if not suggestions:
        st.caption("按当前条件，暂时没有建议合并的轨迹。")
    else:
        st.caption(
            f"共 {len(suggestions)} 组建议，优先展示匹配度较高的前 20 组。差异分越低，越可能是同一名球员。"
        )
        for a, b, score in suggestions[:20]:
            cols = st.columns([2, 2, 2, 4, 2])
            current_a = roster["assignments"].get(str(a), "(unassigned)")
            current_b = roster["assignments"].get(str(b), "(unassigned)")
            cols[0].markdown(f"**#{a}** \u2192 #{b}")
            cols[1].caption(f"差异分 {score:.2f}")
            cols[2].text(
                f"{player_labels.get(current_a, unassigned)} / {player_labels.get(current_b, unassigned)}"
            )
            target = cols[3].selectbox(
                "关联到同一名球员",
                ["(skip)"] + [pid for pid, _, _ in players_flat],
                index=0,
                key=f"merge_target_{run_id}_{a}_{b}",
                label_visibility="collapsed",
                format_func=lambda pid: player_labels.get(pid, "暂不合并"),
            )
            if cols[4].button("合并", key=f"merge_accept_{run_id}_{a}_{b}",
                              disabled=(target == "(skip)"),
                              width='stretch'):
                roster["assignments"][str(a)] = target
                roster["assignments"][str(b)] = target
                save_roster(roster_path, roster)
                st.toast(f"已合并轨迹 #{a} 和 #{b}",
                         icon=":material/merge:")
                st.cache_data.clear()
                st.rerun()


# ---------------------------------------------------------------------------
# Step 3 — Save + preview aggregation
# ---------------------------------------------------------------------------


step = 4 if positions and players_flat else 3
st.markdown(f"### {step} · 保存与预览")

if st.button("保存球员名单", type="primary"):
    save_roster(roster_path, roster)
    st.toast("已保存本场球员名单", icon=":material/save:")
    st.cache_data.clear()

if roster.get("assignments"):
    st.markdown("##### 球员统计预览")
    agg = apply_roster_to_kpis(kpis_df, roster)
    agg.loc[agg["player_id"] == "_unassigned", "display"] = "未关联轨迹"
    # Move display column first
    if "display" in agg.columns:
        cols = ["display"] + [c for c in agg.columns if c != "display"]
        agg = agg[cols]
    agg["Team"] = agg["team"].map(TEAM_LABEL).fillna("未分队")
    agg = agg[[
        "display", "Team", "track_count", "seen_s",
        "distance_m", "top_speed_ms", "sprint_count",
        "possession_s", "duel_s",
    ]].sort_values("distance_m", ascending=False).reset_index(drop=True)

    st.dataframe(
        agg,
        width='stretch',
        hide_index=True,
        height=320,
        column_config={
            "display": st.column_config.TextColumn("球员"),
            "Team": st.column_config.TextColumn("球队", width="small"),
            "track_count": st.column_config.NumberColumn("轨迹数"),
            "seen_s": st.column_config.NumberColumn("出现时长（秒）", format="%.1f"),
            "distance_m": st.column_config.NumberColumn("跑动距离（米）", format="%.1f"),
            "top_speed_ms": st.column_config.NumberColumn("最高速度（米/秒）", format="%.2f"),
            "sprint_count": st.column_config.NumberColumn("冲刺次数"),
            "possession_s": st.column_config.NumberColumn("控球时长（秒）", format="%.1f"),
            "duel_s": st.column_config.NumberColumn("对抗时长（秒）", format="%.1f"),
        },
    )
    st.caption("保存后，前往「比赛复盘」，在侧栏选择按球员汇总，即可查看合并后的统计。")
