from _shared import inject_css,output_dir_picker
from tactics_board import show_board
import streamlit as st
inject_css()
st.set_page_config(page_title="2D 战术板 · 绿茵智析")
st.markdown('<div class="fa-hero"><h1>原片与 2D 战术板</h1><span class="tag">绿茵智析</span></div>',unsafe_allow_html=True)
folder=output_dir_picker()
show_board(folder,standalone=True)
