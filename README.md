# 🎯 AI Interview Prep Assistant

An agentic mock-interview app. Upload your resume, choose a role, and an AI interviewer asks
questions grounded in your real experience, scores each answer, probes weak spots, and
generates a final improvement report.

**Live demo:** <your-streamlit-link>
**Demo video:** <your-video-link>

## Features
- **LLM API:** Claude (Anthropic) powers the interviewer and report writer
- **Prompt engineering:** role/level-aware system prompt with strict interview rules
- **RAG:** resume + job description are chunked and indexed (TF-IDF); relevant chunks are retrieved per question
- **Tools:** `search_resume` (retrieval) and `record_score` (structured scoring)
- **Agent:** tool-use loop that plans questions, adapts follow-ups to weak answers, and ends with a report

## Architecture
```mermaid
flowchart LR
    U[User] --> UI[Streamlit UI]
    UI -->|resume + JD| IDX[Chunk + TF-IDF Index]
    UI -->|answer| AG[Agent Loop]
    AG <-->|tool calls| T1[search_resume]
    AG <-->|tool calls| T2[record_score]
    T1 --> IDX
    AG <--> LLM[Claude API]
    T2 --> S[(Session Scores)]
    S --> R[Final Report Generator] --> LLM
    AG --> UI
```

## Run locally
```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY="your-key"
streamlit run app.py
```

## Deploy
Push to GitHub, then deploy on share.streamlit.io and add `ANTHROPIC_API_KEY` under Advanced settings → Secrets.

## Tech stack
Python, Streamlit, Anthropic API, scikit-learn, pypdf
