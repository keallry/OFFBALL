"""绿茵智析 · 基于 futsalAnalytics（MIT）的本机中文入口。"""
from pathlib import Path
import sys
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
st.set_page_config(page_title="OFFBALL · 五人制复盘", page_icon="⚽", layout="wide",
                   initial_sidebar_state="auto",menu_items={"Get help":None,"Report a bug":None,"About":None})
pages = [
    st.Page("pages/1_Analyse.py", title="导入视频", icon=":material/add_to_queue:",default=True),
    st.Page("pages/6_Board.py", title="2D 战术板", icon=":material/sports_soccer:",url_path="Board"),
    st.Page("pages/2_Viewer.py", title="比赛复盘", icon=":material/analytics:",url_path="Viewer"),
    st.Page("pages/3_Roster.py", title="球员名单", icon=":material/groups:",url_path="Roster"),
    st.Page("pages/4_Coach.py", title="AI 教练", icon=":material/psychology:",url_path="Coach"),
    st.Page("pages/5_Knowledge.py", title="RAG 实验室", icon=":material/school:",url_path="Knowledge")
]
page=st.navigation(pages,position="hidden")
st.html("""
<style>
[data-testid="stStatusWidget"],#MainMenu,footer,[data-testid="stInputInstructions"]{display:none!important}
/* Keep Streamlit's own sidebar controls: opening the menu must not rerun the match. */
[data-testid="stToolbar"]{visibility:hidden!important;pointer-events:none!important}
[data-testid="stHeader"]{background:transparent;pointer-events:none!important}
[data-testid="stSidebar"][aria-expanded="false"] [data-testid="stSidebarCollapseButton"]{display:none!important}
[data-testid="stSidebar"][aria-expanded="true"] [data-testid="stSidebarCollapseButton"],
button[data-testid="stExpandSidebarButton"]{
  position:fixed!important;top:8px;left:16px;z-index:1000;margin-left:0!important;
  visibility:visible!important;pointer-events:auto!important;width:max-content;height:44px;
}
[data-testid="stSidebarCollapseButton"] button,button[data-testid="stExpandSidebarButton"]{
  display:inline-flex;align-items:center;justify-content:center;gap:9px;
  height:44px;min-width:116px;margin:0;padding:0 14px;border-radius:12px;
  background:#12362b;border:1px solid #316551;color:#d8fceb;
  font-size:14px;font-weight:600;white-space:nowrap;cursor:pointer;touch-action:manipulation;
  box-shadow:0 3px 10px #0002;
}
[data-testid="stSidebarCollapseButton"] button:hover,button[data-testid="stExpandSidebarButton"]:hover{
  background:#194f3e;border-color:#50d6a0;
}
[data-testid="stSidebarCollapseButton"] button:focus-visible,button[data-testid="stExpandSidebarButton"]:focus-visible{
  outline:2px solid #6bfac4;outline-offset:2px;
}
[data-testid="stSidebarCollapseButton"] button>span,button[data-testid="stExpandSidebarButton"]>span{display:none}
[data-testid="stSidebarCollapseButton"] button::before,button[data-testid="stExpandSidebarButton"]::before{
  content:"";width:17px;height:14px;border:1.6px solid #69e8b1;border-radius:3px;
  background:linear-gradient(to right,#69e8b1 0 5px,transparent 5px);
}
button[data-testid="stExpandSidebarButton"]::before{
  border:0;border-radius:0;height:14px;
  background:linear-gradient(#69e8b1 0 2px,transparent 2px 6px,#69e8b1 6px 8px,transparent 8px 12px,#69e8b1 12px);
}
[data-testid="stSidebarCollapseButton"] button::after{content:"收起菜单"}
button[data-testid="stExpandSidebarButton"]::after{content:"展开菜单"}
[data-testid="stMainBlockContainer"]{max-width:1190px!important;padding:4rem 3.9vw 4rem!important}
[data-testid="stAppViewContainer"]{background:radial-gradient(85% 65% at 86% 0%,#0b2921 0%,transparent 74%),#081511}
[data-testid="stSidebar"]{background:#0c1d18;border-right:1px solid #203831}
[data-testid="stSidebarUserContent"]{padding-top:.7rem}
[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"]{padding:.64rem .9rem;border-radius:.7rem}
[data-testid="stPageLink-NavLink"][aria-current="page"]{background-color:#153d30!important}
[data-testid="stFileUploaderDropzoneInstructions"] div>span, [data-testid="stFileUploaderDropzoneInstructions"] small,
[data-testid="stFileUploaderDropzone"] button {font-size:0!important}
[data-testid="stFileUploaderDropzoneInstructions"] div>span::after{content:"将录像拖到这里";font-size:.98rem}
[data-testid="stFileUploaderDropzoneInstructions"] small::after{content:"单个视频不超过 500 MB";font-size:.84rem}
[data-testid="stFileUploaderDropzone"] button::after{content:"选择视频";font-size:.95rem}
[data-testid="stBaseButton-primary"]{color:#05281b!important;font-weight:700;border-radius:10px}
[data-testid="stBaseButton-primary"] p{font-weight:700}
[data-testid="stVerticalBlockBorderWrapper"]{border-color:#29433a!important;border-radius:18px!important}
[data-testid="stTabs"] button p{font-size:1.04rem;font-weight:600}
[data-testid="stTabs"] [role=tablist]{gap:1.6rem}
[data-testid="stTabs"] [role=tab]{height:3.2rem}
[data-testid="stCaptionContainer"]{color:#a0bdb1}
[data-testid="stSidebar"] hr{margin:.6rem 0}
.pv-logo{display:flex;align-items:center;gap:12px;font-weight:750;font-size:1.35rem;letter-spacing:.07em;padding:0 0 1.5rem}
.pv-icon{position:relative;display:inline-block;width:36px;height:29px;border:2px solid #46dfa5;border-radius:6px;background:linear-gradient(90deg,transparent 47%,#46dfa5 47% 53%,transparent 53%)}
.pv-icon:after{content:'';border:1.6px solid #46dfa5;border-radius:50%;background:#113e30;position:absolute;inset:6px 9px}
.pv-hero{position:relative;isolation:isolate;overflow:hidden;padding:27px 30px 29px;border:1px solid #22644b;border-radius:19px;background:linear-gradient(112deg,#0c2a21,#124b37);margin:0 0 6px}
.pv-hero b{font-size:.82rem;letter-spacing:.17em;color:#67e7af}
.pv-hero h1{padding:.38rem 0 .45rem;color:#f4fff8;font-size:clamp(1.85rem,3vw,2.45rem);font-weight:740;letter-spacing:.01em}
.pv-hero p{margin:0;color:#c3ded2;line-height:1.8;font-size:.98rem}
.pv-hero svg{height:136%;position:absolute;right:-3%;top:-17%;transform:rotate(-12deg);opacity:.50;z-index:-1}
@media(max-width:850px){.pv-hero svg{opacity:.14}.pv-hero{padding:22px}.pv-hero p{max-width:90%}}
</style>""")
with st.sidebar:
    st.html('<div class="pv-logo"><span class="pv-icon"></span>OFFBALL</div>')
    for p in pages:st.page_link(p,width="stretch")
    st.divider()
page.run()
