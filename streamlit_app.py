import streamlit as st
from voice_assistant.voice_controller import start_background_voice_assistant, get_voice_state
from object_memory.database import create_database

st.set_page_config(page_title="VisionMate AI", page_icon="👁️", layout="wide")

@st.cache_resource
def boot_assistant():
    return start_background_voice_assistant()

create_database()
boot_assistant()

st.markdown("""
<style>
.block-container {max-width: 1180px; padding-top: 2rem;}
.hero {padding: 1.7rem; border-radius: 18px; background: linear-gradient(120deg,#102a43,#176b87); color: white;}
.hero h1 {color: white;} .hero p {color: #e5f3f8;}
.card {padding: 1.2rem; border: 1px solid rgba(128,128,128,.35); border-radius: 14px; min-height: 145px;}
</style>
""", unsafe_allow_html=True)

state = get_voice_state()
st.markdown('<div class="hero"><h1>👁️ VisionMate AI</h1><p>Your voice-first intelligent assistive companion</p></div>', unsafe_allow_html=True)
st.subheader("Welcome")
st.write("VisionMate uses YOLO object detection, local scene-description logic, object memory and RapidOCR. No LLM or Gemini API is required.")
a, b = st.columns(2)
with a:
    st.metric("Assistant status", state.get("status", "Starting"))
with b:
    st.metric("Active feature", state.get("active_feature") or "None")
st.divider()
st.subheader("Voice command guide")
cards = [
    ("👁️ Scene Understanding", "Say **Describe the scene**. YOLO identifies objects and describes their camera-relative positions."),
    ("🧠 Object Memory", "Say **Remember this scene** to save observations, or ask **Where is my bottle?**"),
    ("📖 Smart Reader", "Say **Read text**, point the camera at the page, then say **Capture text**."),
    ("⏹️ Stop", "Say **Stop** to stop the active camera feature."),
]
cols = st.columns(2)
for i, (title, desc) in enumerate(cards):
    with cols[i % 2]:
        st.markdown(f'<div class="card"><h4>{title}</h4><p>{desc}</p></div>', unsafe_allow_html=True)
if state.get("last_command"):
    st.caption("Last recognised command: " + state["last_command"])
if state.get("error"):
    st.warning(state["error"])
st.caption("Keep this Streamlit tab open. Camera windows open separately on your laptop.")
st.caption("VisionMate AI • YOLO-powered assistive technology • Offline scene description")

@st.fragment(run_every="2s")
def refresh_status():
    current = get_voice_state()
    st.subheader("Live assistant status")
    st.info(current.get("status", "Starting"))
    if current.get("active_feature"):
        st.success("Active: " + current["active_feature"])
    if current.get("error"):
        st.warning(current["error"])
refresh_status()
