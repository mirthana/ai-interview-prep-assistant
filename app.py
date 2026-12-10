import os
import streamlit as st
import anthropic
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MODEL = "claude-sonnet-4-6"

st.set_page_config(page_title="AI Interview Prep Assistant", page_icon="🎯")


# ---------- LLM client ----------
def get_client():
    key = None
    try:
        key = st.secrets["ANTHROPIC_API_KEY"]
    except Exception:
        key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        st.error("ANTHROPIC_API_KEY not found. Add it in Streamlit Secrets or a .env file.")
        st.stop()
    return anthropic.Anthropic(api_key=key)


# ---------- RAG: chunk + TF-IDF retrieval ----------
def extract_text(uploaded):
    if uploaded.name.lower().endswith(".pdf"):
        reader = PdfReader(uploaded)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return uploaded.read().decode("utf-8", errors="ignore")


def chunk_text(text, size=500, overlap=100):
    text = " ".join(text.split())
    chunks, i = [], 0
    while i < len(text):
        chunks.append(text[i : i + size])
        i += size - overlap
    return [c for c in chunks if c.strip()]


def build_index(text):
    chunks = chunk_text(text)
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(chunks)
    return {"chunks": chunks, "vectorizer": vectorizer, "matrix": matrix}


def retrieve(query, k=3):
    idx = st.session_state.index
    q = idx["vectorizer"].transform([query])
    scores = cosine_similarity(q, idx["matrix"])[0]
    top = scores.argsort()[::-1][:k]
    return [idx["chunks"][i] for i in top if scores[i] > 0]


# ---------- Tools the agent can call ----------
TOOLS = [
    {
        "name": "search_resume",
        "description": "Search the candidate's resume and job description for relevant details. "
                       "Use this before asking a question so it is grounded in the candidate's real experience.",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Topic or skill to look up"}},
            "required": ["query"],
        },
    },
    {
        "name": "record_score",
        "description": "Record a score for the candidate's latest answer. Call this after every answer.",
        "input_schema": {
            "type": "object",
            "properties": {
                "question": {"type": "string"},
                "score": {"type": "integer", "description": "1 to 10"},
                "strengths": {"type": "string"},
                "improvements": {"type": "string"},
            },
            "required": ["question", "score", "strengths", "improvements"],
        },
    },
]


def run_tool(name, args):
    if name == "search_resume":
        hits = retrieve(args["query"])
        return "\n---\n".join(hits) if hits else "No relevant info found."
    if name == "record_score":
        st.session_state.scores.append(args)
        return "Score recorded."
    return "Unknown tool."


# ---------- Agent loop ----------
def build_system_prompt(role, level, n_questions):
    return f"""You are an expert interviewer running a mock interview for the role of {role} ({level} level).

Rules:
1. Ask ONE question at a time. Plan about {n_questions} questions: mix of technical, behavioral and resume-based.
2. Before each question, call search_resume to ground it in the candidate's real projects and skills.
3. After the candidate answers, call record_score, then give 2-3 lines of feedback and ask the next question.
4. If an answer scores 5 or below, ask a follow-up probing the same topic before moving on.
5. After question {n_questions}, thank the candidate and tell them to click 'Generate final report'.
Keep responses short and professional."""


def agent_turn(user_text):
    client = get_client()
    msgs = st.session_state.api_messages
    msgs.append({"role": "user", "content": user_text})
    while True:
        resp = client.messages.create(
            model=MODEL, max_tokens=1000,
            system=st.session_state.system, tools=TOOLS, messages=msgs,
        )
        msgs.append({"role": "assistant", "content": resp.content})
        if resp.stop_reason != "tool_use":
            break
        results = []
        for block in resp.content:
            if block.type == "tool_use":
                results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": run_tool(block.name, block.input),
                })
        msgs.append({"role": "user", "content": results})
    return "".join(b.text for b in resp.content if b.type == "text")


def final_report():
    client = get_client()
    scores = st.session_state.scores
    prompt = (
        "Write a final interview report in markdown with: overall score /10, top strengths, "
        "areas to improve, and a 5-point action plan. Base it on these recorded scores:\n"
        f"{scores}"
    )
    resp = client.messages.create(
        model=MODEL, max_tokens=1200, messages=[{"role": "user", "content": prompt}]
    )
    return resp.content[0].text


# ---------- UI ----------
st.title("🎯 AI Interview Prep Assistant")
st.caption("Upload your resume, pick a role, and practice with an AI interviewer that adapts to your answers.")

for key, default in [("chat", []), ("api_messages", []), ("scores", []), ("index", None), ("system", None)]:
    if key not in st.session_state:
        st.session_state[key] = default

with st.sidebar:
    st.header("Setup")
    role = st.text_input("Target role", "Python Developer")
    level = st.selectbox("Level", ["Fresher", "Junior", "Mid", "Senior"])
    n_q = st.slider("Number of questions", 3, 10, 5)
    resume = st.file_uploader("Resume (PDF or TXT)", type=["pdf", "txt"])
    jd = st.text_area("Job description (optional)")

    if st.button("Start interview", type="primary"):
        if not resume:
            st.warning("Please upload your resume first.")
        else:
            text = extract_text(resume) + "\n\nJOB DESCRIPTION:\n" + jd
            st.session_state.index = build_index(text)
            st.session_state.system = build_system_prompt(role, level, n_q)
            st.session_state.chat, st.session_state.api_messages, st.session_state.scores = [], [], []
            with st.spinner("Interviewer is preparing..."):
                first = agent_turn("Please start the interview.")
            st.session_state.chat.append(("assistant", first))

for who, text in st.session_state.chat:
    with st.chat_message(who):
        st.markdown(text)

if st.session_state.system:
    answer = st.chat_input("Type your answer...")
    if answer:
        st.session_state.chat.append(("user", answer))
        with st.spinner("Evaluating..."):
            reply = agent_turn(answer)
        st.session_state.chat.append(("assistant", reply))
        st.rerun()

    if st.session_state.scores:
        with st.sidebar:
            st.divider()
            avg = sum(s["score"] for s in st.session_state.scores) / len(st.session_state.scores)
            st.metric("Average score", f"{avg:.1f} / 10")
            if st.button("Generate final report"):
                with st.spinner("Writing report..."):
                    st.session_state.report = final_report()

if st.session_state.get("report"):
    st.divider()
    st.subheader("📋 Final Report")
    st.markdown(st.session_state.report)
else:
    if not st.session_state.system:
        st.info("👈 Upload your resume in the sidebar and click **Start interview**.")
