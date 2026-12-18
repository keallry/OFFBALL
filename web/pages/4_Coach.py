"""数据可视化 → API 初读 → 本地检索 → API 复核。"""
import json
from pathlib import Path
import streamlit as st
from _shared import inject_css,output_dir_picker
from coach_core import (SERVICES,CoachError,signature,request_body,call_api,check_response,check_saved)
from coach_view import KB,camera_for,camera_card,current_facts,chart,hits_ui
from pitch_knowledge import search

inject_css()
st.markdown('<div class="pv-hero"><b>绿茵智析　/　赛后复盘</b><h1>AI 教练</h1><p>先看图表，根据问题找证据，最后对照训练笔记复核。</p></div>',unsafe_allow_html=True)
st.caption("看图和查资料都不调用 API。初读与复核分别需要你确认一次；不要把密钥发到聊天里。")
st.page_link('pages/5_Knowledge.py',label='先学怎么搭建知识库',icon=':material/school:')
folder=output_dir_picker()
cam=camera_for(folder)
camera_card(cam)
if (folder/'.run.lock').exists():
    st.warning('比赛还在处理中或未正常结束。请先确认分析完成，再发送稳定的图表。')
    st.stop()
screen=check_saved(folder)
fixed=cam['mode']=='fixed'
use_screen=bool(screen)
if screen and (folder/'positions.jsonl').exists():
    use_screen=st.radio('图表来源',['独立画面抽样','已有跟踪日志'],horizontal=True)[0:2]=='独立'
confirm=False
if fixed and not use_screen and (folder/'cal.npy').exists() and (folder/'positions.jsonl').exists():
    confirm=st.checkbox('我已复核：全程固定全景、场地为 40 × 20 米、标定与分队可靠、甲队五人位置有效。')
facts=current_facts(folder,cam,confirm,use_screen)
if not facts:
    st.info('还没有可用图表。请在「导入视频」打开这段录像并完成画面分析或场地标定。')
    st.stop()
st.subheader("① 本场图表")
chart(facts)
if confirm and '甲队中位宽度估计米' not in facts:
    st.warning('五人有效样本不足、记录异常或发生换标。本次不输出宽度。')
ss=st.session_state
seed=ss.pop('lesson_seed',None)
tag=signature([folder.name,facts])
qkey='coach_q_'+tag
mkey='coach_kb_'+tag
if seed:
    ss[qkey]=seed[0]
    ss[mkey]='示例库' if seed[1]=='demo' else '我的资料'
default='移动镜头下，哪些片段需要回看以核对遮挡和漏检？' if not fixed else '如何检查跟踪换号和球衣分队错误？'
question=st.text_input('你想让教练重点看什么？',value=default if qkey not in ss else None,key=qkey,max_chars=450)
if not (question or '').strip():st.warning('请先输入一个复盘问题。');st.stop()
service=st.selectbox('模型服务商', list(SERVICES))
st.caption('本次模型：'+SERVICES[service][1]+'。按服务商计费，只传下方列出的内容，不传视频、图片、球员名单、文件名或整座知识库。')
def show_output(response,refs,final=False):
    st.caption('模型草稿 · 已核对引用编号，仍需人工确认原文是否支持结论。')
    st.text('观察：'+response['观察'])
    st.text('复核办法：'+response['复核办法'])
    st.write('引用的图表片段')
    st.dataframe([r for r in facts['图表'] if r['证据'] in response['图表编号']],hide_index=True,width='stretch')
    if final:
        st.write('引用的资料原文')
        hits_ui([h for h in refs if h['id'] in response['资料编号']])
def api_panel(body,refs=None):
    final=bool(refs)
    token=signature([tag,service,body])
    store_key='reply_'+token
    result=ss.get(store_key)
    if result:
        show_output(result,refs,final)
        if st.button('清除这一轮结果',key='clear_'+token):
            ss.pop(store_key,None)
            st.rerun()
        return result
    with st.expander("检查实际发送的请求正文（不含密钥）"):
        st.caption(SERVICES[service][0])
        st.json(body,expanded=True)
    with st.form('pay_'+token,clear_on_submit=True):
        key=st.text_input(service+" API 密钥",type="password",autocomplete="off",help="仅本次请求使用，不保存到文件。")
        agree=st.checkbox('我已核对请求，允许将' + ('图表、问题、初读和所列原文片段' if final else '图表数据和问题') + '发送给 '+service+'，了解会产生 API 费用。')
        go=st.form_submit_button('发送一次，结合资料复核' if final else '发送一次，分析图表',type='primary')
    if go:
        try:
            with st.spinner('正在请求模型…'):
                answer=call_api(service,body,key,agree)
                ss[store_key]=check_response(answer,facts,refs)
        except CoachError as e:st.error(str(e))
        else:st.rerun()
    return None
st.subheader('② 模型初读')
st.caption('先不提供战术资料，让模型只看图表。也可以跳过初读，在下面练习检索。')
first=api_panel(request_body(service,facts,question))
st.subheader('③ 本地检索')
mode='demo' if st.radio("查哪个库？",['我的资料','示例库'],horizontal=True,key=mkey)=='示例库' else 'own'
if mode=='demo':st.warning('仅用于练习：以下示例由项目提供，不是你的战术资料。')
query=st.text_input('检索问题，可自行改写',value=first['检索问题'] if first else question,key='lookup_'+signature([tag,question,first]),max_chars=500)
k=st.slider('最多引用几段',1,5,3)
hits=search(query,KB,k=k,mode=mode)
hits_ui(hits)
if not hits:
    st.page_link('pages/5_Knowledge.py',label='查看分块或添加笔记',icon=':material/menu_book:')
st.subheader('④ 结合资料复核')
if first and hits:
    st.caption("对照初读与原文。回答只能引用上面检索到的资料，不能将教练建议当成比赛里发生的事。")
    api_panel(request_body(service,facts,question,first,hits),hits)
elif not first:st.caption('初读完成后，才可进行第二轮 API 复核。')
else:st.caption('没有相关片段，不发起第二轮调用。')
