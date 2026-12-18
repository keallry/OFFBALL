"""教学用本地 RAG 检索实验台。"""
import streamlit as st
from pathlib import Path
from _shared import inject_css
from pitch_knowledge import list_chunks,search
from coach_view import KB,save_note,hits_ui,CoachError
inject_css()
st.markdown('<div class="pv-hero"><b>绿茵智析　/　动手学习</b><h1>RAG 实验室</h1><p>先看机器找到了哪一段，再决定是否让模型用它回答。</p></div>',unsafe_allow_html=True)
st.caption('本页只在本机处理资料，不调用模型。示例是练习笔记，不是正式教材，也不是本场比赛事实。')
mode='demo' if st.radio('选择知识库',['示例库','我的资料'],horizontal=True,key='lab_mode')=='示例库' else 'own'
st.subheader('① 导入原文，查看切片')
if mode=='own':
    with st.expander('添加本地笔记',expanded=not bool(list_chunks(KB,'own'))):
        file=st.file_uploader('上传一份 UTF-8 纯文本或 Markdown 笔记，最大 512 KB',type=['txt','md'])
        name=st.text_input('或输入笔记标题',placeholder="校队训练笔记")
        text=st.text_area('粘贴原文，用空行或标题分段',placeholder='每次只提交一种来源。')
        if st.button("保存并切片",type="primary"):
            try:
                if file is not None and text.strip():raise CoachError('请只选文件或粘贴原文中的一种。')
                if file is not None and file.size>512*1024:raise CoachError('单份文件不能超过 512 KB。')
                content=file.getvalue().decode("utf-8-sig") if file is not None else text
                if not any(p.strip() and not p.strip().startswith('#') for p in content.splitlines()):raise CoachError('请提供正文，不能只有标题。')
                title=save_note(Path(file.name).stem if file is not None else name,content)
                st.success('已保存在本机：'+title)
            except CoachError as e:st.error(str(e))
            except UnicodeError:st.error('请转换为 UTF-8 纯文本。')
            except OSError:st.error('资料未保存，请检查本机目录。')
        st.caption('资料保存在本机 work/fa-run/coach_notes。切片与检索时直接读取，仅支持文本，PDF 等文件暂不支持。')
chunks=list_chunks(KB,mode)
if not chunks:st.info('正式库目前为空。可先切到「示例库」练习，或添加第一条笔记。');st.stop()
if mode=='own':st.caption('按标题、空行和句末切分，每段最多 210 个字符，不重叠；片段保留文档名和原文位置。')
else:st.caption('六段独立示例已预先切好。要观察一篇原文怎么分段，请在「我的资料」中粘贴两段文字。')
st.metric('可供检索的片段',len(chunks))
with st.expander('查看本地片段与编号'):
    idx=st.selectbox('选择片段',range(len(chunks)),format_func=lambda i:chunks[i]['id']+' · '+chunks[i]['source'])
    st.caption(chunks[idx]['locator'])
    st.text(chunks[idx]['text'])
st.subheader('② 试着检索')
question=st.text_input("问题",value='移动镜头下为什么看不全队员？' if mode=='demo' else '丢球后谁保护中路？',key='lab_'+mode)
k=st.slider('最多取几段（Top K）',1,5,3)
hits=search(question,KB,k,mode=mode)
hits_ui(hits)
with st.expander('为什么排在前面？'):
    st.write('程序把“保护中路”拆成“保护、护中、中路”。它先合并部分同义表达，再计算每个词在多少片段出现。越少见的词，权重越高。')
    st.code('词权重 = 1 + ln((片段总数 + 1) / (含该词的片段数 + 1))\n匹配分 = 本段命中词的权重和 / 全库能找到的查询词权重和')
    st.caption('只使用本地词法检索，没有调用嵌入模型。若找不到资料，先改写问题，再检查标题、分段和资料是否覆盖主题。')
st.subheader('③ 把证据和问题拼给模型')
if hits:
    st.code('仅据所列原文回答，逐条标出编号。没有依据就说无法判断。\n问题：'+question+'\n'+'\n'.join('['+r['id']+'] '+r['text'] for r in hits),language=None,wrap_lines=True)
    st.caption('上面是增强后的提示词预览，不是模型回答。AI 教练还会加入当前比赛的图表数据，并要求逐条核对来源。')
    if st.button("带着这个问题去 AI 教练",type='primary'):
        st.session_state['lesson_seed']=(question,mode)
        st.switch_page("pages/4_Coach.py")
st.markdown('**试一试**　把问题改为“昨天射门多少次？”。如果训练笔记没有这场的射门记录，系统就不该编数字。')
