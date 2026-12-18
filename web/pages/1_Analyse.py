"""抖音与本地录像共用一个导入、标定、分析流程。"""
from pathlib import Path
import json, sys, subprocess, os, time, re
import streamlit as st
import cv2
import numpy as np
from streamlit_image_coordinates import streamlit_image_coordinates
from _shared import inject_css, available_runs
from coach_view import camera_for,camera_card,screen_start,preview_clip
from tactics_board import show_board
from sync_media import original, offer_original
from douyin_import import ImportIssue, parse_share, from_file, from_douyin
from futsal_analytics.calibration import save_calibration

inject_css()
ss=st.session_state
def activate(key):
    ss.update(active_run=key,current_import=key,points=[],change_point=None,click_v=0)
    ss.pop('player_proc',None)
    ss.pop('analysis_stop',None)
    st.rerun()

def receive(fn,item):
    try:
        with st.spinner('正在向抖音请求可保存的视频…' if fn is from_douyin else '正在检查视频画面…'):
            key,_=fn(item)
    except ImportIssue as e:
        st.error(str(e))
    except (cv2.error, OSError, ValueError):
        st.error('无法读取或保存视频。请检查文件、磁盘空间，并换用可播放的 MP4。')
    else:
        activate(key)

def landing():
    if not available_runs():st.markdown("""
    <div class="pv-hero">
      <svg viewBox="0 0 340 220" fill="none" stroke="#66efb6" stroke-width="1.5">
       <rect x="10" y="10" width="320" height="200" rx="3"/><circle cx="170" cy="110" r="32"/>
       <path d="M170 10V210 M10 54H65V166H10 M330 54H275V166H330 M10 85H30V135H10 M330 85H310V135H330 M65 87Q89 110 65 133 M275 87Q251 110 275 133"/>
       <path d="M76 164L148 106L244 145L218 60L288 36" stroke="#b3ff71" stroke-width="2.8" stroke-dasharray="6 5"/>
       <g fill="#c5ff99" stroke="#ecffbe"><circle cx="76" cy="164" r="6"/><circle cx="148" cy="106" r="6"/><circle cx="244" cy="145" r="6"/><circle cx="218" cy="60" r="6"/><circle cx="288" cy="36" r="6"/></g>
      </svg>
      <b>绿茵智析　/　五人制足球</b>
      <h1>导入比赛视频</h1>
      <p>自动识别机位，选择场地复盘或画面分析。</p>
    </div>""",unsafe_allow_html=True)
    runs=available_runs()
    if runs:
        selected=ss.get("active_run")
        if selected not in runs:selected=next(iter(runs))
        st.subheader("我的录像",anchor=False)
        preview,actions=st.columns([1.55,1],gap="medium")
        with preview:original(Path(selected),compact=True)
        with actions:
            st.markdown("**当前原片**")
            st.text(runs[selected])
            if st.button("原片与 2D 同步回放",type="primary",icon=":material/play_arrow:",width="stretch"):
                ss["active_run"]=selected
                st.switch_page("pages/6_Board.py")
            if st.button("查看原片与分析设置",width="stretch"):activate(selected)
            offer_original(Path(selected))
        st.markdown("### 导入新录像")
    link,local=st.tabs(["抖音链接","上传本地视频"])
    with link:
        st.write("在抖音打开比赛视频，点 **分享 → 复制链接**，把整段内容粘贴到这里。")
        text=st.text_area("抖音链接或分享文案",placeholder="粘贴分享文案，或输入 https://v.douyin.com/…",height=112,max_chars=4096,label_visibility="collapsed")
        try:canonical=parse_share(text)
        except ImportIssue:canonical=None
        left,right=st.columns([2,3],vertical_alignment="center")
        with left:
            go=st.button("导入抖音视频",type="primary",icon=":material/download:",width="stretch")
        with right:
            if canonical:
                st.link_button("在抖音查看原视频",canonical,icon=":material/open_in_new:")
            elif len(text.strip())>0 and not go:st.caption("请检查是否包含单条抖音作品的分享链接。")
        st.caption('仅导入你有权使用、且抖音允许保存的公开视频。需要登录或无法读取时，可切换到「上传本地视频」。')
        if go:receive(from_douyin,text)
    with local:
        st.write("可以直接上传相机录像，也可以在抖音点 **分享 → 保存本地**，把保存的视频传到这台电脑。")
        upload=st.file_uploader("选择已保存的比赛视频",type=["mp4","avi","mov","mkv","m4v"],label_visibility="collapsed")
        st.caption("支持 MP4、MOV、M4V、AVI、MKV，单个文件不超过 500 MB。录像和分析结果保存在这台电脑。")
        if st.button("导入本地视频",type="primary",icon=":material/upload_file:",width="stretch",disabled=upload is None):
            receive(from_file,upload)
    st.divider()
    runs=available_runs()
    if runs:
        st.page_link("pages/6_Board.py",label="打开 2D 战术板 · 回看跑位",icon=":material/sports_soccer:")
        st.markdown("#### 最近导入")
        for k in list(runs)[:5]:
            one,two=st.columns([4,1],vertical_alignment="center")
            one.write(runs[k])
            if two.button("打开",key="open_"+k,width="stretch"):activate(k)
    else:
        st.markdown("#### 哪种视频适合分析？")
        st.caption("优先选机位固定、能看到球场四角和中线的连续片段。镜头跟拍、混剪或只拍局部时，不适合推算整队站位。")

def cmd_for(folder,meta,record,board,size,stride,start,limit,device):
    def name(s):return str(folder/s)
    args=[sys.executable,"-B","-m","futsal_analytics","--url",name(meta["file"]),
          "--start",str(start),"--calibration",name("cal.npy"),"--no-gui","--device",device,
          "--save-positions",name("positions.jsonl"),"--save-kpis",name("kpis.csv"),
          "--snapshot-every","8","--imgsz",str(size),"--frame-stride",str(stride),
          "--max-frames",str(limit),"--retrain-every","600"]
    if record:args+=["--save-video",name("camera.mp4")]
    if board:args+=["--save-board-video",name("board.mp4")]
    return args

def monitor(folder,proc):
    running=proc.poll() is None
    @st.fragment(run_every=2 if running else None)
    def panel():
        rc=proc.poll()
        if rc is not None:
            if running:
                st.rerun()
            if ss.get("analysis_stop"):
                st.warning('已停止，这场比赛可能只包含部分结果。')
            elif rc or not (folder/'positions.jsonl').exists():
                st.error("分析未完成。请确认视频可播放、模型已安装，并尝试用处理器模式重试。")
            else:
                st.success("分析完成，已保存球员轨迹与统计结果。")
                st.page_link("pages/6_Board.py",label="打开 2D 战术板",icon=":material/sports_soccer:")
                st.page_link("pages/2_Viewer.py",label="查看比赛复盘",icon=":material/analytics:")
            if rc or ss.get("analysis_stop"):
                if st.button("重新设置分析"):
                    ss.pop("player_proc",None)
                    ss.pop("analysis_stop",None)
                    st.rerun()
            return
        st.info("正在分析。你可以到「比赛复盘」查看已经生成的结果。")
        logfile=folder/'progress.log'
        if logfile.exists():
            with logfile.open('rb') as f:
                f.seek(max(0,logfile.stat().st_size-8192))
                nums=re.findall(r'Frame (\d+) . wall',f.read().decode('utf-8','ignore'))
            if nums:
                n=int(nums[-1]);total=max(1,ss.get("total_frames",n))
                st.progress(min(.99,n/total),text=f"已处理 {n} 帧，预计共 {total} 帧")
        for col,(file,label) in zip(st.columns(2),[('_live_camera.jpg','原始画面与追踪标记'),('_live_board.jpg','二维球场')]):
            path=folder/file
            if path.is_file():
                try:col.image(path.read_bytes(),caption=label,width="stretch")
                except OSError:pass
        if st.button("停止分析"):
            if proc.poll() is None:proc.terminate()
            ss["analysis_stop"]=True
            proc.wait(timeout=8)
            (folder/".run.lock").unlink(missing_ok=True)
            st.rerun()
    panel()

def analyse(key):
    folder=Path(key)
    meta=json.loads((folder/'meta.json').read_text('utf-8'))
    if not re.fullmatch(r'source\.(mp4|avi|mov|mkv|m4v)',meta.get('file','')) or not (folder/meta['file']).is_file():
        st.error("没有找到原视频，请重新导入。")
        if st.button("返回导入"):activate(None)
        return
    proc=ss.get('player_proc')
    running=proc is not None and proc.poll() is None
    if st.button("返回导入视频",icon=":material/arrow_back:",disabled=running):activate(None)
    title=meta['title']
    st.subheader(title,anchor=False)
    fps=meta['fps'];count=meta['frames'];duration=count/fps
    st.caption(f"已导入 · {meta['source']}　｜　{meta['width']} × {meta['height']}　｜　{fps:.2f} 帧/秒　｜　{duration:.1f} 秒")
    if proc is not None:
        original(folder)
        monitor(folder,proc)
        return
    if (folder/'.run.lock').is_file() and time.time()-(folder/'.run.lock').stat().st_mtime<180:
        original(folder)
        st.warning("这场比赛正在其他会话中分析，请稍后到「比赛复盘」查看。")
        return
    show_board(folder,setup=False)
    camera=camera_for(folder)
    camera_card(camera)
    lightweight=camera['mode']!='fixed'
    if not lightweight:
        lightweight=st.radio("分析模式",["全场固定镜头 · 标定球场","局部画面 · 免标定"],key='choice_'+folder.name,horizontal=True)[0:2]=='局部'
    if lightweight:
        st.markdown('### 画面分析')
        screen_start(folder)
        preview_clip(folder,camera)
        return
    if (folder/'positions.jsonl').exists():
        st.page_link("pages/2_Viewer.py",label="已有分析结果，打开比赛复盘",icon=":material/analytics:")
        st.page_link("pages/4_Coach.py",label="查看图表与 AI 教练",icon=":material/psychology:")
        st.caption("想换一段时间或重新标定？再次导入原视频即可，新结果不会覆盖本场。")
        return
    st.markdown("### 选择画面，标出球场")
    st.caption('请选择机位固定、能看清六个点的画面。点击顺序：左上角 → 上边中点 → 右上角 → 右下角 → 下边中点 → 左下角。')
    if meta['width']<meta['height']:st.warning('这是竖屏录像。如果球场边线不完整，请换全景视频，不要猜测场地位置。')
    index=st.slider("预览帧",0,count-1,0,key="frame_"+key) if count>1 else 0
    cap=cv2.VideoCapture(str(folder/meta['file']))
    try:
        if index:cap.set(cv2.CAP_PROP_POS_FRAMES,index)
        ok,img=cap.read()
    finally:cap.release()
    if not ok:st.error("该帧不可读，请换一帧。");return
    if ss.get("preview_mark")!=(key,index):
        ss.update(preview_mark=(key,index),points=[],change_point=None,click_v=ss.get("click_v",0)+1)
    pts=ss["points"];replace=ss.get("change_point")
    labels=['左上角','上边中点','右上角','右下角','下边中点','左下角']
    h,w=img.shape[:2]
    if len(pts)>1:cv2.polylines(img,[np.asarray(pts,np.int32)],len(pts)==6,(120,245,93),max(2,w//440))
    for i,(x,y) in enumerate(pts,1):
        r=max(10,w//80)
        cv2.circle(img,(x,y),r,(135,250,65),-1)
        cv2.putText(img,str(i),(x-r//2,y+r//2),cv2.FONT_HERSHEY_SIMPLEX,r/22,(10,38,26),2,cv2.LINE_AA)
    a,b=st.columns([4,1.3])
    with a:
        if len(pts)<6 or replace is not None:
            nxt=replace if replace is not None else len(pts)
            st.info(f'第 {nxt+1} / 6 点：请点击「{labels[nxt]}」')
        else:st.success('已标出全部六点。请检查边框是否贴合球场。')
        rgb=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
        factor=min(1,1280/w,900/h)
        if factor<1:rgb=cv2.resize(rgb,(int(w*factor),int(h*factor)))
        click=streamlit_image_coordinates(rgb,width='stretch',key=f"point_{key}_{ss['click_v']}",cursor='crosshair',image_format='JPEG')
        if click and (len(pts)<6 or replace is not None):
            xy=(max(0,min(w-1,round(click['x']*w/click['width']))),max(0,min(h-1,round(click['y']*h/click['height']))))
            if replace is None:pts.append(xy)
            else:pts[replace]=xy
            ss.update(change_point=None,click_v=ss["click_v"]+1)
            st.rerun()
    with b:
        st.caption("点击已标位置可调整")
        for i,label in enumerate(labels):
            if st.button(f'{i+1}　{label}',key='replace_'+str(i),disabled=i>=len(pts),width='stretch'):
                ss.update(change_point=i,click_v=ss["click_v"]+1);st.rerun()
        if st.button("清空重标",width="stretch"):
            ss.update(points=[],change_point=None,click_v=ss["click_v"]+1);st.rerun()
    if len(pts)!=6 or replace is not None:return
    corners=np.array([pts[i] for i in (0,2,3,5)],dtype=np.float32)
    if len(set(pts))<6 or not cv2.isContourConvex(corners) or cv2.contourArea(corners,oriented=True)<w*h*.01:
        st.warning("球场角点重复、交叉或顺序有误，请检查后再试。");return
    st.markdown('### 分析设置')
    st.caption("按 40 × 20 米、固定机位的五人制场地估算。实际场地不符时，不要把距离或速度当作实测值。")
    a,b=st.columns(2)
    start=int(a.number_input("开始时间（秒）",min_value=0,max_value=max(0,int(duration-.001)),value=0,step=1))
    length=b.selectbox("分析范围",["前 30 秒","前 60 秒","一直到结尾"])
    remain=max(1,count-round(start*fps))
    limit=remain if length=="一直到结尾" else min(remain,round(fps*(30 if length=="前 30 秒" else 60)))
    with st.expander("画质和录像选项"):
        size=st.select_slider('检测分辨率（像素）',options=[320,480,640,768,960],value=640)
        stride=st.selectbox('采样间隔',[1,2,3,4],format_func=lambda x:'每帧分析' if x==1 else f'每 {x} 帧分析一次')
        device=st.radio('运行方式',['自动选择','仅使用处理器'],horizontal=True)
        camera=st.checkbox("保存带追踪标记的录像",value=True)
        board=st.checkbox("保存二维战术板录像",value=True)
    if st.button("保存标定并开始分析",type="primary",width="stretch"):
        if not Path('yolo11n.pt').is_file():
            st.error("未找到本机模型，请用项目自带的启动程序重新打开。");return
        save_calibration(np.asarray(pts,dtype=np.float32),folder/'cal.npy')
        (folder/"time_base.json").write_text(json.dumps({"start_s":start,"limit":limit,"stride":stride}),encoding="utf8")
        args=cmd_for(folder,meta,camera,board,size,stride,start,limit,'cpu' if device=='仅使用处理器' else 'auto')
        ss.update(total_frames=limit,active_run=key)
        try:
            with (folder/'progress.log').open('wb') as log:
                ss["player_proc"]=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,
                      creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        except OSError:st.error("无法启动分析，请关闭后重新打开本机程序。");return
        st.rerun()

current=ss.get('current_import')
if current and current in available_runs():
    analyse(current)
else:
    landing()
