"""
Structured QA — Local-First Document Q&A App

A Streamlit application for answering questions about uploaded documents
using the Mozilla.ai structured-qa blueprint approach:
  1. Extract document sections via PyMuPDF4LLM
  2. Find relevant sections using an LLM
  3. Answer questions grounded in section content

No cloud APIs, no vector databases — everything runs locally.
"""

from io import BytesIO
from pathlib import Path
import shutil

import pymupdf
import streamlit as st

from structured_qa.config import ANSWER_PROMPT, DEFAULT_MODEL, FIND_PROMPT
from structured_qa.model_loaders import load_llama_cpp_model
from structured_qa.preprocessing import document_to_sections_dir
from structured_qa.workflow import find_retrieve_answer, find_retrieve_answer_stream

# ──────────────────────────── Page Config ────────────────────────────

st.set_page_config(
    page_title="Structured Document Q&A",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────── Custom CSS ─────────────────────────────

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global CSS Overrides */
    .stApp {
        background: linear-gradient(135deg, #e0f2fe 0%, #f8fafc 50%, #ecfeff 100%) !important;
        font-family: 'Inter', sans-serif;
        color: #0f172a;
    }

    h1, h2, h3, h4, h5, h6 {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        font-weight: 700 !important;
        letter-spacing: -0.5px !important;
        color: #0f172a !important;
    }

    /* Glow Header Banner */
    .main-header {
        position: relative;
        background: rgba(255, 255, 255, 0.75);
        backdrop-filter: blur(20px);
        border: 1px solid rgba(14, 165, 233, 0.18);
        border-radius: 20px;
        padding: 2.2rem 2.5rem;
        margin-bottom: 2rem;
        box-shadow: 0 15px 35px rgba(14, 165, 233, 0.08);
        overflow: hidden;
    }

    .main-header::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 4px;
        background: linear-gradient(90deg, #0284c7, #06b6d4, #3b82f6);
    }

    .main-header h1 {
        font-size: 2.6rem;
        background: linear-gradient(120deg, #0284c7 0%, #0369a1 50%, #0891b2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0 0 0.5rem 0;
        font-weight: 800 !important;
    }

    .main-header p {
        color: #475569;
        font-size: 1.05rem;
        margin: 0;
        font-weight: 400;
    }

    /* Blueprint badge */
    .blueprint-badge {
        display: inline-block;
        background: linear-gradient(135deg, #0284c7 0%, #06b6d4 100%);
        color: white;
        padding: 0.3rem 0.8rem;
        border-radius: 30px;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.8px;
        text-transform: uppercase;
        margin-bottom: 0.8rem;
        box-shadow: 0 4px 12px rgba(14, 165, 233, 0.2);
    }

    /* Premium glassmorphic containers */
    .glass-card {
        background: rgba(255, 255, 255, 0.65);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(14, 165, 233, 0.15);
        border-radius: 16px;
        padding: 1.8rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 25px rgba(14, 165, 233, 0.05);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        color: #0f172a;
    }

    .glass-card:hover {
        border-color: rgba(6, 182, 212, 0.4);
        box-shadow: 0 15px 35px rgba(14, 165, 233, 0.12);
        transform: translateY(-2px);
    }

    /* Sidebar Custom Styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #f0f9ff 0%, #e0f2fe 100%) !important;
        border-right: 1px solid rgba(14, 165, 233, 0.18);
    }

    /* Modern Pills */
    .section-pill {
        display: inline-block;
        background: rgba(14, 165, 233, 0.06);
        color: #0369a1;
        padding: 0.45rem 1rem;
        border-radius: 30px;
        font-size: 0.85rem;
        margin: 0.25rem;
        border: 1px solid rgba(14, 165, 233, 0.18);
        font-weight: 500;
        transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1);
        box-shadow: 0 2px 8px rgba(14, 165, 233, 0.05);
    }

    .section-pill:hover {
        background: rgba(6, 182, 212, 0.12);
        border-color: rgba(6, 182, 212, 0.4);
        color: #0891b2;
        transform: scale(1.04);
        box-shadow: 0 4px 12px rgba(6, 182, 212, 0.15);
    }

    .consulted-pill {
        background: rgba(16, 185, 129, 0.08) !important;
        color: #047857 !important;
        border-color: rgba(16, 185, 129, 0.25) !important;
        box-shadow: 0 2px 10px rgba(16, 185, 129, 0.08) !important;
    }

    /* Workflow visual guide */
    .step-box {
        display: flex;
        align-items: center;
        gap: 0.6rem;
        background: rgba(14, 165, 233, 0.05);
        border: 1px solid rgba(14, 165, 233, 0.15);
        color: #0284c7;
        padding: 0.6rem 1rem;
        border-radius: 12px;
        font-size: 0.85rem;
        font-weight: 600;
        margin-bottom: 0.6rem;
    }

    /* Custom Streamlit chat tweaks */
    div[data-testid="stChatMessage"] {
        background-color: rgba(255, 255, 255, 0.6) !important;
        border: 1px solid rgba(14, 165, 233, 0.12) !important;
        border-radius: 14px !important;
        padding: 1.2rem !important;
        box-shadow: 0 4px 15px rgba(0,0,0,0.04) !important;
        color: #0f172a !important;
    }

    /* Info container */
    .info-container {
        background: rgba(14, 165, 233, 0.04);
        border-left: 4px solid #0284c7;
        padding: 1.2rem;
        border-radius: 0 14px 14px 0;
        margin: 1.2rem 0;
        font-size: 0.9rem;
        color: #334155;
        border-top: 1px solid rgba(14, 165, 233, 0.08);
        border-bottom: 1px solid rgba(14, 165, 233, 0.08);
        border-right: 1px solid rgba(14, 165, 233, 0.08);
    }
    
    /* Interactive custom tooltips/headers */
    .section-title {
        color: #0284c7;
        font-size: 1.1rem;
        margin-bottom: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ──────────────────────────── Sidebar ────────────────────────────────

with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    st.markdown("---")

    model_choice = st.selectbox(
        "🤖 Model Selection",
        options=[
            "bartowski/Qwen2.5-1.5B-Instruct-GGUF/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",
            "bartowski/Qwen2.5-3B-Instruct-GGUF/Qwen2.5-3B-Instruct-Q4_K_M.gguf",
            "bartowski/Qwen2.5-3B-Instruct-GGUF/Qwen2.5-3B-Instruct-Q8_0.gguf",
            "bartowski/Qwen2.5-7B-Instruct-GGUF/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        ],
        index=0,
        help="1.5B is ultra-fast (~3GB RAM), 3B is balanced (~6GB RAM), 7B is accurate (~10GB RAM)",
    )

    st.markdown("---")
    st.markdown("### 📋 Structured-QA Workflow")
    st.markdown(
        """
        <div class="step-box"><span>📄</span><span>1. Extract Content</span></div>
        <div style="color: #475569; font-size: 0.8rem; margin: -0.2rem 0 0.8rem 1rem; line-height: 1.4;">
            PyMuPDF4LLM splits document into structured markdown headings.
        </div>
        <div class="step-box"><span>🔍</span><span>2. Locate Section</span></div>
        <div style="color: #475569; font-size: 0.8rem; margin: -0.2rem 0 0.8rem 1rem; line-height: 1.4;">
            LLM evaluates section titles to find the exact target section.
        </div>
        <div class="step-box"><span>📖</span><span>3. Retrieve Content</span></div>
        <div style="color: #475569; font-size: 0.8rem; margin: -0.2rem 0 0.8rem 1rem; line-height: 1.4;">
            The matched section is retrieved directly from disk.
        </div>
        <div class="step-box"><span>💡</span><span>4. Formulate Answer</span></div>
        <div style="color: #475569; font-size: 0.8rem; margin: -0.2rem 0 0.8rem 1rem; line-height: 1.4;">
            LLM generates answers constrained to retrieved content.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")

    # Clear options in sidebar
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    if st.button("🔄 Reset Document", use_container_width=True):
        st.session_state.messages = []
        st.session_state.sections = None
        st.session_state.sections_dir = None
        # Clean section cache directory if exists
        sections_cache = Path("output_sections")
        if sections_cache.exists():
            shutil.rmtree(sections_cache)
        st.rerun()

# ──────────────────────────── Header ─────────────────────────────────

st.markdown(
    """
    <div class="main-header">
        <div class="blueprint-badge">Mozilla.ai Local RAG Blueprint</div>
        <h1>🔮 Structured Document Q&A</h1>
        <p>Lightweight, intelligent structured document exploration powered by PyMuPDF4LLM and Llama.cpp.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ──────────────────────────── Session State ──────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []
if "sections" not in st.session_state:
    st.session_state.sections = None
if "sections_dir" not in st.session_state:
    st.session_state.sections_dir = None

# ──────────────────────────── Model Loading ──────────────────────────

@st.cache_resource
def load_model(model_id):
    """Load the LLM model (cached so it loads only once)."""
    from huggingface_hub import hf_hub_download
    org, repo, filename = model_id.split("/")
    
    # Pre-download the model using huggingface_hub to show progress and details in Streamlit
    with st.spinner(f"📥 Downloading LLM model '{filename}' (approx. 1-2 GB if 4-bit)...\n\nThis only happens on first use, please keep this page open. Subsequent requests will load instantly."):
        hf_hub_download(repo_id=f"{org}/{repo}", filename=filename)
        
    with st.spinner(f"🤖 Loading '{filename}' into local RAM memory..."):
        return load_llama_cpp_model(model_id)

# ──────────────────────────── Document Processing ────────────────────

@st.cache_resource
def convert_to_sections(uploaded_file_bytes, file_name, output_dir):
    """Convert uploaded document bytes to structured sections."""
    doc = pymupdf.open("pdf", uploaded_file_bytes)
    return document_to_sections_dir(doc, output_dir)

# ──────────────────────────── UI Layout ──────────────────────────────

col_main, col_preview = st.columns([7, 4])

with col_preview:
    st.markdown('<div class="section-title">📂 Document Context</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Upload Document (PDF)",
        type=["pdf"],
        label_visibility="collapsed",
        help="Upload a PDF document to begin",
    )

    if uploaded_file is not None:
        output_dir = f"output_sections/{uploaded_file.name}"
        
        try:
            with st.spinner("🔄 Segmenting document into heading sections..."):
                file_bytes = uploaded_file.read()
                section_names = convert_to_sections(
                    file_bytes, uploaded_file.name, output_dir
                )
                sections = [
                    f.stem for f in Path(output_dir).iterdir() if f.suffix == ".txt"
                ]
                st.session_state.sections = sections
                st.session_state.sections_dir = output_dir

            st.markdown("---")
            st.markdown(f"**📄 Document**: `{uploaded_file.name}`")
            st.markdown(f"**📑 Sections Extracted**: `{len(sections)}`")

            # Section inspection dropdown
            st.markdown('<div class="section-title" style="margin-top: 1.5rem;">🔍 Preview Section Content</div>', unsafe_allow_html=True)
            selected_section = st.selectbox(
                "Select a section to preview its content:",
                options=sections,
                index=0,
                label_visibility="collapsed"
            )

            if selected_section:
                section_path = Path(output_dir) / f"{selected_section}.txt"
                if section_path.exists():
                    content = section_path.read_text()
                    st.text_area(
                        "Section Content Preview",
                        value=content,
                        height=250,
                        disabled=True,
                        label_visibility="collapsed"
                    )
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")

    else:
        st.markdown(
            """
            <div class="glass-card" style="text-align: center; padding: 2rem; margin-top: 0.5rem;">
                <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">📁</div>
                <div style="color: #1e293b; font-size: 0.95rem; font-weight: 500;">
                    Please upload a PDF document
                </div>
                <div style="color: #64748b; font-size: 0.8rem; margin-top: 0.3rem;">
                    Sections will be automatically extracted and loaded here for search.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with col_main:
    st.markdown('<div class="section-title">💬 Conversation Hub</div>', unsafe_allow_html=True)

    if uploaded_file is not None and st.session_state.sections:
        # Display list of extracted sections in the main view
        pills_html = "".join(f'<span class="section-pill">{s}</span>' for s in st.session_state.sections)
        st.markdown(
            f'<div style="margin: 0 0 1.2rem 0; padding: 0.8rem; background: rgba(14, 165, 233, 0.04); border-radius: 12px; border: 1px solid rgba(14, 165, 233, 0.15);">'
            f'<span style="color: #0284c7; font-size: 0.8rem; font-weight: 600; text-transform: uppercase;">Available Sections:</span><br>'
            f'<div style="margin-top: 0.4rem;">{pills_html}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="info-container">'
            "💡 **Find-Retrieve-Answer Loop active**: The LLM will identify the target section, "
            "extract the content, and answer. If it needs more context, "
            "it will continue checking subsequent sections."
            "</div>",
            unsafe_allow_html=True,
        )

        # Show Chat Messages
        chat_container = st.container()
        with chat_container:
            for message in st.session_state.messages:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])
                    if "sections_checked" in message:
                        checked_pills = "".join(
                            f'<span class="section-pill consulted-pill">{s}</span>'
                            for s in message["sections_checked"]
                        )
                        st.markdown(
                            f'<div style="margin-top: 0.6rem;">'
                            f'<span style="color: #0369a1; font-size: 0.75rem; font-weight: 600;">Sections Checked:</span><br>'
                            f"{checked_pills}</div>",
                            unsafe_allow_html=True,
                        )

        # Chat Input
        question = st.chat_input("Ask a question about the document...")

        if question:
            # Add user message
            st.session_state.messages.append({"role": "user", "content": question})
            with chat_container:
                with st.chat_message("user"):
                    st.markdown(question)

            # Generate response
            with chat_container:
                with st.chat_message("assistant"):
                    # Show interactive steps placeholder
                    step_placeholder = st.empty()
                    step_placeholder.markdown(
                        """
                        <div class="glass-card" style="padding: 1rem; border-left: 3px solid #0284c7;">
                            <span style="color: #0284c7; font-weight: 600;">🔄 Find-Retrieve-Answer loop initialized...</span>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                    
                    model = load_model(model_choice)
                    
                    # Initialize streaming workflow
                    stream = find_retrieve_answer_stream(
                        question=question,
                        model=model,
                        sections_dir=st.session_state.sections_dir,
                        find_prompt=FIND_PROMPT,
                        answer_prompt=ANSWER_PROMPT,
                    )
                    
                    answer = ""
                    sections_checked = []
                    
                    # Placeholder for streaming text
                    answer_placeholder = st.empty()
                    
                    for chunk_type, chunk_data in stream:
                        if chunk_type == "step":
                            step_placeholder.markdown(
                                f"""
                                <div class="glass-card" style="padding: 1rem; border-left: 3px solid #06b6d4;">
                                    <span style="color: #06b6d4; font-weight: 600;">🔍 {chunk_data}</span>
                                </div>
                                """,
                                unsafe_allow_html=True
                            )
                        elif chunk_type == "token":
                            answer += chunk_data
                            # Render partial markdown answer
                            answer_placeholder.markdown(answer)
                        elif chunk_type == "final":
                            answer, sections_checked = chunk_data
                    
                    # Clean up the step indicator
                    step_placeholder.empty()
                    
                    # Render final complete markdown answer
                    answer_placeholder.markdown(answer)

                    # Show final consulted sections
                    checked_pills = "".join(
                        f'<span class="section-pill consulted-pill">{s}</span>'
                        for s in sections_checked
                    )
                    st.markdown(
                        f'<div style="margin-top: 0.6rem;">'
                        f'<span style="color: #0369a1; font-size: 0.75rem; font-weight: 600;">Sections Checked:</span><br>'
                        f"{checked_pills}</div>",
                        unsafe_allow_html=True,
                    )

            # Save to history
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "sections_checked": sections_checked,
                }
            )

    else:
        st.markdown(
            """
            <div class="glass-card" style="text-align: center; padding: 4rem; margin-top: 0.5rem;">
                <div style="font-size: 3.5rem; margin-bottom: 1.2rem;">🔮</div>
                <div style="color: #0f172a; font-size: 1.2rem; font-weight: 600;">
                    Document Q&A Environment Ready
                </div>
                <div style="color: #475569; font-size: 0.9rem; margin-top: 0.5rem; max-width: 420px; margin-left: auto; margin-right: auto; line-height: 1.5;">
                    Please upload a PDF document in the right sidebar to parse it and enable local question answering.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )