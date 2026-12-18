"""中文界面共用层；检索、图表和视频分析均在本机。"""
from pathlib import Path
import json, os, hashlib, re
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from camera_check import inspect_camera
from coach_core import (MODES, CoachError, check_saved, save_screen, inspect_tracks, packet, snapshot, signature)
from sync_media import analyse_motion, motion_for, count_series

KB=Path("coach_notes")
@st.cache_data(show_spinner=False,max_entries=32)
def _cached(src,stamp):
    return inspect_camera(src)

def camera_for(folder):
    try:
        _,src=snapshot(folder)
        return _cached(str(src),src.stat().st_mtime_ns)
    except (OSError,ValueError,TypeError,KeyError):
        return {'mode':'unknown','samples':[],'reason':'原视频不可用，无法核实机位。'}

def camera_card(camera):
    n=len(camera['samples']); m=camera.get('moving_pairs',0)
    st.markdown(f"**镜头检查　·　{MODES[camera['mode']]}**")
    st.caption(camera['reason']+f"　全片抽样 {n} 个区间，检测到明显运镜 {m} 个、疑似切镜 {camera.get('cut_pairs',0)} 个。")
    if n:
        with st.expander("查看判断依据：背景运动"):
            table=pd.DataFrame([{'起始秒':s['t0'],'结束秒':s['t'],'估计位移（像素）':s.get('shift_px'),
                         '状态':dict(stable='稳定',moving='运镜',uncertain='待核实',cut='疑似切镜').get(s.get('status'),'待核实')} for s in camera['samples']])
            st.dataframe(table,hide_index=True,width='stretch')
            st.caption('抽样可能漏掉短暂移动。像素位移反映画面变化，不是球员跑动距离。')

def screen_start(folder):
    try:m,src=snapshot(folder)
    except (OSError,ValueError,KeyError):
        st.warning('原视频无法读取，无法抽样。');return
    st.caption("本机逐帧检测人物并连接短轨迹，单段最多 30 秒。重新生成会更新本条记录的点位和人数图，不会修改原片。")
    duration=m['frames']/m['fps']
    key=folder.name
    a,b=st.columns(2)
    start=a.number_input('片段开始（秒）',min_value=0,max_value=max(0,int(duration-.001)),value=0,key='s_'+key)
    span=b.number_input('片段长度（秒）',min_value=1,max_value=30,value=max(1,min(30,int(duration+.999))),key='d_'+key)
    st.caption(f'实际范围：{start:.1f} 至 {min(duration,start+span):.1f} 秒。')
    if st.button("生成连续 2D 回放",type='primary',key='sample_'+key):
        progress=st.progress(0.,text='本地检测人物框…')
        try:
            results=analyse_motion(src,start,span,progress=lambda n:progress.progress(max(0.,min(1.,float(n))),text=f"逐帧检测与关联 · {float(n):.0%}"))
            save_screen(folder,results)
            st.session_state['active_run']=folder.as_posix()
        except (ValueError,OSError,CoachError) as e:
            st.error(str(e) if not isinstance(e,OSError) else '请确认本机模型、视频和输出目录可用。')
        except Exception:
            st.error('画面检测未完成。请检查本机模型和视频格式，或换更短的片段。')
        else:st.rerun()
        finally:progress.empty()

def chart(facts):
    df=pd.DataFrame(facts["图表"])
    st.caption(facts['画面统计口径']+"。按时间段取中位值，缺失不计为零。")
    fig=go.Figure(go.Scatter(x=df['开始秒'],y=df['框数中位值'],mode='lines+markers',
        customdata=df[['证据','末次采样秒','有效样本']].values.tolist(),
        hovertemplate='%{customdata[0]} · %{x} 至 %{customdata[1]} 秒<br>框数中位值 %{y} · %{customdata[2]} 次采样<extra></extra>',
        connectgaps=False,line={'width':2.5,'color':'#38dfa4'},marker={'size':7}))
    fig.update_layout(height=245,margin=dict(l=10,r=12,b=15,t=12),paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
         xaxis=dict(title="片段起点（原视频秒）",gridcolor='#254438'),
         yaxis=dict(title="人物框数中位值",rangemode="tozero",gridcolor='#254438'))
    st.plotly_chart(fig,width='stretch',config={'displayModeBar':False})
    if '相邻帧甲乙换标次数' in facts:
        l,r=st.columns(2)
        l.metric('相邻帧甲乙换标',f"{facts['相邻帧甲乙换标次数']} 次")
        r.metric('涉及跟踪编号',f"{facts['换标涉及编号数']} 个")
        st.caption("同一编号在相邻帧被标为不同队。可能是错分或跟踪换人，不是已证实的误判数。")
    if '甲队中位宽度估计米' in facts:
        st.metric('甲队五人横向宽度中位值',str(facts['甲队中位宽度估计米'])+' 米')
    st.info(facts['分析边界'])
    with st.expander('查看图表原值和证据编号'):
        st.dataframe(df,width="stretch",hide_index=True)

def current_facts(folder,camera,confirm=False,use_screen=True):
    screen=check_saved(folder) if use_screen else None
    if not screen and not (Path(folder)/"positions.jsonl").is_file():
        motion=motion_for(folder)
        if motion:screen=count_series(motion)
    track=inspect_tracks(folder) if not screen else None
    return packet(camera,track,screen,confirmed=confirm)

def preview_clip(folder,camera):
    f=current_facts(folder,camera)
    if f:
        chart(f)
        st.page_link('pages/4_Coach.py',label="从这张图进入 AI 教练",icon=":material/psychology:")
    else:st.info("生成连续 2D 回放后，这里会显示人物框变化。")

def hits_ui(hits):
    if not hits:
        st.info("没有找到可以引用的相关片段。请换一个问题或补充资料。")
    for h in hits:
        with st.container(border=True):
            st.text(f"{h['id']}　·　{h['source']}　·　{h['locator']}")
            st.text(h['text'])
            st.caption("命中："+'、'.join(h['matched'][:14])+f"　｜　词匹配分 {h['score']:.3f}（不是可信度）")

def save_note(name,text):
    name=re.sub(r'[^\w\u3400-\u9fff-]','_',name,flags=re.UNICODE).strip('_')[:44] or '未命名'
    text=text.strip()
    data=text.encode('utf-8')
    if not data or b'\x00' in data or len(data)>512*1024:raise CoachError('请输入有效文字，单份不超过 512 KB。')
    KB.mkdir(exist_ok=True)
    if KB.is_symlink() or bool(getattr(KB.lstat(),'st_file_attributes',0)&0x400) or KB.resolve().parent!=Path.cwd().resolve():
        raise CoachError("资料目录无效。")
    files=list(KB.glob('*'))
    if any(p.is_symlink() for p in files):raise CoachError('请勿在资料目录中使用链接。')
    if len(files)>=128 or sum(p.stat().st_size for p in files)+len(data)>4*1024**2:
        raise CoachError('本地练习库限 128 份、共 4 MB。请先整理笔记。')
    p=KB/(name+'_'+hashlib.sha256(data).hexdigest()[:8]+'.md')
    if p.exists():raise CoachError("这份同名同内容的资料已经导入。")
    with p.open("xb") as f:f.write(data)
    return p.name
