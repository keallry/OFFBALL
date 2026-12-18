"""2D 战术板：优先读取原轨迹；只在原片逐字节一致时关联另一场的标定结果。"""
import json
import math
import re
from pathlib import Path
import streamlit as st
import streamlit.components.v1 as components
from _shared import available_runs
from coach_core import snapshot,check_saved
from coach_view import camera_for,screen_start

from sync_media import identity as _identity, media_sources, motion_for, original, offer_original

def _time_base(d):
    p=d/"time_base.json"
    if p.is_file():
        return max(0.,float(json.loads(p.read_text("utf8"))["start_s"]))
    if (d/"progress.log").is_file():
        with (d/"progress.log").open('rb') as f:
            m=re.search(rb'Seeking to (\d+)s',f.read(10000))
            if m:return float(m[1])
    return 0.

def _point(x,y):
    x=float(x);y=float(y)
    if not (math.isfinite(x) and math.isfinite(y)):raise ValueError()
    return [round(x,2),round(y,2)]

def _frames(directory,start,end):
    rows=[]
    base=_time_base(directory)
    with (directory/"positions.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            try:
                r=json.loads(line)
                t=round(base+float(r["t"]),3)
                if not math.isfinite(t) or t<start or t>=end or (rows and t<=rows[-1][0]):continue
                players=[]
                for item in r["players"]:
                    team=int(item["team"])
                    players.append([int(item["id"]),team if team in (0,1,-1) else 2,*_point(item["x"],item["y"])])
                ball=r.get("ball")
                rows.append([t,int(r['frame']),players,_point(ball["x"],ball["y"]) if ball else None])
            except (TypeError,KeyError,ValueError,OverflowError):continue
    return rows

def data_sources(folder):
    folder=Path(folder)
    sources=[]
    screen=check_saved(folder) or {}
    start=max(0.,float(screen.get('start_s',0)))
    end=start+float(screen['duration_s']) if screen.get('duration_s') else float('inf')
    meta,src=snapshot(folder)
    for key in [folder.as_posix()]+[q for q in available_runs() if q!=folder.as_posix()]:
        other=Path(key)
        if not (other/"positions.jsonl").is_file() or (other/".run.lock").exists():continue
        try:
            if other!=folder:
                _,candidate=snapshot(other)
                if src.stat().st_size!=candidate.stat().st_size or _identity(src)!=_identity(candidate):continue
            records=_frames(other,0 if other==folder else start,float('inf') if other==folder else end)
            if records and any(r[2] or r[3] for r in records):
                if other!=folder and end!=float('inf') and (records[0][0]>start+.15 or records[-1][0]+.15<end):
                    continue
                sources.append((other,records))
                break
        except (OSError,KeyError,ValueError,TypeError):continue
    return sources

def player_html(rows, mode, media=None, tracks=None):
    payload = tracks if mode=="motion" and tracks else {}
    labels = payload.get("kits",{}).get("labels",[])
    status = payload.get("ball",{}).get("status",[])
    data = json.dumps({"rows":rows, "mode":mode, "media":media or [],
                       "kits":{"labels":labels}, "ballStatus":status},
                      separators=(",",":"), allow_nan=False)
    return (Path(__file__).with_name("tactics_player.html").read_text("utf8")
            .replace("__DATA__",data.replace("<",r"\u003c")))


def show_board(folder, camera=None, *, standalone=False, setup=True):
    folder = Path(folder)
    if not standalone:
        st.subheader("原片与 2D 战术板")
    try:
        meta, _ = snapshot(folder)
    except (OSError, ValueError, KeyError, TypeError):
        st.warning("无法读取本场原片，请重新选择录像。")
        return
    if standalone:
        st.text(str(meta.get("title","比赛录像"))[:80])
    try:
        options = [(p,rs,"field") for p,rs in data_sources(folder) if p is not None]
    except (OSError, ValueError, KeyError, TypeError):
        options = []
    motion = motion_for(folder)
    if motion:
        options.insert(0,(None,motion["rows"],"motion"))
    if not options:
        original(folder)
        offer_original(folder)
        st.info("原片可以直接播放。生成连续 2D 回放后，左右画面会共用一条时间轴。")
        if setup:
            screen_start(folder)
        else:
            st.page_link("pages/6_Board.py",label="选择片段，生成连续 2D 回放",icon=":material/sports_soccer:")
        return
    choice=0
    if len(options)>1:
        if (camera or camera_for(folder))["mode"]=="fixed":
            options.reverse()
        choice=st.radio("点位来源",list(range(len(options))),
                        format_func=lambda i:"逐帧跟踪 · 画面位置" if options[i][2]=="motion" else "原标定 · 球场投影",
                        horizontal=True,key="basis_"+folder.name+str(standalone))
    src,rows,mode=options[choice]
    if mode=="field":
        mode="fixed" if (camera or camera_for(folder))["mode"]=="fixed" else "approx"
    if mode=="motion":
        note="脚下色环对应球衣分组，灰色为未定。橙色标记是足球，虚线为短时补点。位置跟随镜头，不代表实测距离。"
        if not motion.get("kits"):
            note="这是旧版点位，请在下方重新生成回放以识别球队和足球。"
    elif mode=="approx":
        note="旧标定示意 · 运镜会使位置和分队失真，不用于测距"
    else:
        note="原标定投影 · 编号为跟踪号，不是球衣号"
    st.sidebar.markdown("###### 同步回放")
    st.sidebar.write(f"{len(rows)} 帧 · {meta['fps']:.2f} 帧/秒")
    if mode=="motion" and motion.get("kits"):
        states=motion["ball"]["status"]
        st.sidebar.caption(f"足球：{states.count(1)} 帧检测 · {states.count(2)} 帧补点 · {states.count(0)} 帧未见")
    media = media_sources(folder)
    if not media:
        original(folder)
    # Give the paired viewer room on touch screens without leaving a tall gap on desktop.
    st.html('''<style>
    @media(min-width:1000px){
      iframe[srcdoc*="pv2d"]{height:clamp(512px, calc(27vw + 142px), 546px)!important}
    }
    </style>''')
    components.html(player_html(rows,mode,media,motion),height=596,scrolling=True)
    st.caption(note)
    if not standalone:
        st.page_link("pages/6_Board.py",label="进入独立战术板，换片段或下载原片",icon=":material/open_in_full:")
        return
    a,b=st.columns(2)
    with a:
        offer_original(folder)
    with b:
        st.download_button("保存 2D 网页（不含原片）",player_html(rows,mode,tracks=motion).encode("utf8"),
                           file_name="绿茵智析-2D战术板.html",mime="text/html",key="download_board",on_click="ignore")
    with st.expander("重新选择片段 · 生成连续 2D 回放"):
        screen_start(folder)
    if src is not None:
        with st.expander("历史导出 · 战术板与标注画面"):
            for col,name,title in zip(st.columns(2),["board.mp4","camera.mp4"],["原版二维战术板","标注画面"]):
                file=src/name
                if file.is_file() and not file.is_symlink():
                    col.write(title)
                    with file.open("rb") as f:
                        head=f.read(250000)
                        f.seek(max(0,file.stat().st_size-250000))
                        if b'avc1' in head+f.read():col.video(str(file))
                    with file.open("rb") as f:
                        col.download_button("下载"+title,f,file_name=name,mime="video/mp4",on_click="ignore")
                else:
                    col.caption("未保存"+title)
