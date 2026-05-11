# Customer Support Insight Platform

An AI-powered platform that ingests e-commerce support tickets and delivers actionable business intelligence: automatic categorisation, sentiment analysis, frustration scoring, trending issue detection, and RAG-based agent reply suggestions.

**Tech Stack:** Python · FastAPI · Groq (LLaMA 3) · ChromaDB · Sentence-Transformers · Streamlit · SQLite · Docker

---

## Architecture

```
CSV/API → FastAPI Backend → AI Pipeline (Groq LLM + ChromaDB RAG) → SQLite
                                                                        ↓
                                                           Streamlit Dashboard
```

## Quick Start

### Prerequisites
- Python 3.11+
- Docker & Docker Compose
- Groq API key

### 1. Clone & configure
```bash
git clone https://github.com/yourusername/customer-insight-platform
cd customer-insight-platform

```

### 2. Run with Docker (recommended)
```bash
docker-compose up --build
```
- **API + Swagger UI:** http://localhost:8000/docs
- **Dashboard:** http://localhost:8501

### 3. Or run locally
```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8000

# In another terminal
cd frontend
pip install streamlit requests pandas plotly
streamlit run app.py
```

---

## Generate & Upload Test Data

```bash
# Generate 5,000 synthetic tickets
cd data
python generate_synthetic.py --rows 5000 --out tickets.csv

# Upload via API
curl -X POST http://localhost:8000/tickets/bulk \
  -F "file=@tickets.csv"
```

AI enrichment (Groq LLM + ChromaDB) runs automatically in the background.

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Health check |
| POST | `/tickets/` | Create single ticket |
| POST | `/tickets/bulk` | Bulk CSV upload |
| GET | `/tickets/` | List tickets (filterable) |
| GET | `/tickets/{id}` | Get ticket detail |
| GET | `/insights/` | Aggregated insights |
| POST | `/insights/agent-assist` | RAG-powered reply suggestion |
| GET | `/insights/report/weekly` | LLM executive summary |

Full interactive docs at `/docs` (Swagger UI).

---

## AI Design Decisions

Summary:

- **Groq + llama-3.1-8b-instant:** Fast (~200ms), cheap, and accurate enough for structured JSON extraction at scale. Single LLM call per ticket returns all enrichment fields simultaneously.
- **Sentence-Transformers (local):** `all-MiniLM-L6-v2` runs on CPU in ~30ms with zero API cost — critical for embedding 50k tickets economically.
- **ChromaDB:** Persistent vector store for RAG. Agents retrieve similar resolved tickets as context for reply generation.
- **Tenacity retries:** Handles Groq rate limits gracefully with exponential backoff.

---

## Business Thinking

- 3 leadership insights
- Cost reduction mechanisms
- Revenue & retention impact
- Recommended KPIs



## Project Structure

```
customer-insight-platform/
├── backend/
    ├──.env
│   ├── main.py              # FastAPI app entry point
│   ├── config.py            # Pydantic settings
│   ├── database.py          # SQLAlchemy models + session
│   ├── schemas.py           # Pydantic request/response schemas
│   ├── ai_pipeline.py       # Groq LLM enrichment pipeline
│   ├── vector_store.py      # ChromaDB wrapper
│   ├── routers/
│   │   ├── tickets.py       # Ticket CRUD + bulk upload
│   │   └── insights.py      # Analytics + agent assist
│   └── requirements.txt
├── frontend/
│   └── app.py               # Streamlit dashboard
├── data/
│   └── generate_synthetic.py
├── .github/workflows/ci.yml
├── Dockerfile
├── docker-compose.yml

```
