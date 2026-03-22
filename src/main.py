import os
import hashlib
import uuid
import shutil
from datetime import datetime, timezone
from io import BytesIO

import streamlit as st
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from sentence_transformers import CrossEncoder

from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

# Import các hàm tiện ích của bạn
from app_config import load_project_env, resolve_device, get_unified_vector_db_path
from chatbot_utility import get_chapter_list
from get_yt_video import get_yt_video_link
from observability import get_logger
from qa_engine import answer_from_sources, generate_quiz_from_sources
from fast_ingest import run_ingest  # Hàm nạp dữ liệu từ Sidebar

# --- KHỞI TẠO CẤU HÌNH ---
working_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = load_project_env(working_dir)
DEVICE = resolve_device()
UNIFIED_VECTOR_DB_PATH = get_unified_vector_db_path(parent_dir)
subjects_list = ["Physics", "Chemistry", "Biology", "Math"]
logger = get_logger()

# --- CÁC HÀM GET RESOURCE (DÙNG CACHE) ---
@st.cache_resource(show_spinner=False)
def get_embeddings():
    model_name = "paraphrase-multilingual-MiniLM-L12-v2" 
    return HuggingFaceEmbeddings(model_name=model_name, model_kwargs={"device": DEVICE})

@st.cache_resource(show_spinner=False)
def get_vectorstore():
    if not os.path.exists(UNIFIED_VECTOR_DB_PATH):
        os.makedirs(os.path.dirname(UNIFIED_VECTOR_DB_PATH), exist_ok=True)
        return None
    return Chroma(persist_directory=UNIFIED_VECTOR_DB_PATH, embedding_function=get_embeddings())

@st.cache_resource(show_spinner=False)
def get_llm():
    return ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

@st.cache_resource(show_spinner=False)
def get_reranker():
    try: return CrossEncoder("BAAI/bge-reranker-base")
    except: return None

# --- GIAO DIỆN CHÍNH ---
st.set_page_config(page_title="Study Sphere", page_icon="🎓", layout="centered")
st.markdown("<h1 style='text-align: center;'>Study Sphere Learning Assistant</h1>", unsafe_allow_html=True)

# Khởi tạo Session State
for key in ["chat_history", "video_history", "citation_history", "session_id"]:
    if key not in st.session_state:
        st.session_state[key] = [] if "history" in key else uuid.uuid4().hex[:12]

# --- SIDEBAR QUẢN LÝ ---
with st.sidebar:
    st.title("🎓 Study Sphere")
    
    st.header("🔍 Chế độ truy vấn")
    source_mode = st.radio("Chọn nguồn tài liệu:", ["Selected Subjects", "My Documents"], index=1)
    
    selected_subject = None
    selected_chapter = ""
    
    if source_mode == "Selected Subjects":
        selected_subject = st.selectbox("Chọn môn học:", subjects_list)
        selected_chapter = st.text_input("Nhập tên chương (để trống nếu hỏi tất cả):")

    st.divider()
    st.header("📂 Quản lý kho tri thức")
    uploaded_files = st.file_uploader("Tải lên tài liệu PDF mới", type="pdf", accept_multiple_files=True)

    if st.button("🚀 Cập nhật hệ thống"):
        if uploaded_files:
            with st.status("Đang xử lý dữ liệu...", expanded=True) as status:
                st.cache_resource.clear()
                save_path = os.path.join(parent_dir, "data", "my_doc")
                os.makedirs(save_path, exist_ok=True)
                for f in uploaded_files:
                    with open(os.path.join(save_path, f.name), "wb") as pf:
                        pf.write(f.getbuffer())
                st.write("🧠 Đang cập nhật não bộ AI...")
                num = run_ingest() # Gọi từ fast_ingest.py
                status.update(label=f"Thành công! Đã nạp {num} đoạn kiến thức.", state="complete")
            st.rerun()

    if st.button("🗑️ Xóa sạch dữ liệu"):
        st.cache_resource.clear()
        shutil.rmtree(os.path.join(parent_dir, "data", "my_doc"), ignore_errors=True)
        shutil.rmtree(UNIFIED_VECTOR_DB_PATH, ignore_errors=True)
        os.makedirs(os.path.join(parent_dir, "data", "my_doc"), exist_ok=True)
        st.error("💥 Đã dọn dẹp sạch sẽ kho lưu trữ và bộ nhớ đệm!")
        st.rerun()

# --- LOGIC KIỂM TRA TRẠNG THÁI CHAT ---
active_vectorstore = get_vectorstore()
# Ô chat mở khi đã có Database trong máy
chat_ready = active_vectorstore is not None 

if not chat_ready:
    st.info("👋 Chào Mạnh! Hãy tải tài liệu lên ở bên trái và nhấn 'Cập nhật' để bắt đầu nhé.")

# --- HIỂN THỊ LỊCH SỬ CHAT ---
def _render_assistant_tabs(ans, cits, vids):
    t1, t2, t3 = st.tabs(["Câu trả lời", "Nguồn trích dẫn", "Video hỗ trợ"])
    with t1: st.markdown(ans)
    with t2:
        if cits:
            for c in cits: st.caption(f"📄 {c.get('filename')} - Trang {c.get('page')}")
        else: st.write("Không có nguồn cụ thể.")
    with t3:
        if vids:
            for title, link in vids: st.info(f"🔗 [{title}]({link})")

assistant_count = 0
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            _render_assistant_tabs(
                msg["content"], 
                st.session_state.citation_history[assistant_count],
                st.session_state.video_history[assistant_count]
            )
            assistant_count += 1
        else:
            st.markdown(msg["content"])

# --- XỬ LÝ NHẬP LIỆU CHAT ---
user_input = st.chat_input("Hỏi AI về tài liệu của bạn...", disabled=not chat_ready)

if user_input and chat_ready:
    st.session_state.chat_history.append({"role": "user", "content": user_input})
    st.chat_message("user").markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Đang tra cứu kiến thức..."):
            # Logic: Nếu để trống chương thì không dùng filter
            use_filter = True if (source_mode == "Selected Subjects" and selected_chapter.strip()) else False
            
            ans, low_conf, cits = answer_from_sources(
                user_input=user_input,
                selected_subject=selected_subject or "General",
                selected_chapter=selected_chapter.strip() if selected_chapter else "All",
                chat_history=st.session_state.chat_history,
                vectorstore=active_vectorstore,
                llm=get_llm(),
                reranker=get_reranker(),
                query_mode=source_mode,
                output_language="Auto",
                use_metadata_filter=use_filter
            )
            
            # Lấy video liên quan
            vids = []
            if not low_conf:
                t, l = get_yt_video_link(user_input)
                if t and l: vids = [(t[i], l[i]) for i in range(min(2, len(t)))]

            _render_assistant_tabs(ans, cits, vids)
            st.session_state.chat_history.append({"role": "assistant", "content": ans})
            st.session_state.citation_history.append(cits)
            st.session_state.video_history.append(vids)