import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from groq import Groq
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from sqlalchemy.orm import Session
from database import SessionLocal, Ticket
from config import settings
import vector_store

logger = logging.getLogger(__name__)


# Groq client (lazy singleton)

_groq_client: Groq | None = None
_BATCH_CONCURRENCY = 10


def _get_groq() -> Groq:
    global _groq_client
    if _groq_client is None:
        if not settings.groq_api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Add it to your .env file."
            )
        _groq_client = Groq(api_key=settings.groq_api_key)
    return _groq_client



# Low-level LLM call with retry


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
def _call_groq(messages: list[dict], system: str | None = None, max_tokens: int = 512) -> str:
    """
    Call the Groq chat completion endpoint.

    Parameters
    ----------
    messages   : OpenAI-style list of {role, content} dicts (user / assistant turns).
    system     : Optional system prompt prepended to the conversation.
    max_tokens : Hard cap on response length.

    Returns
    -------
    str : The model's reply, whitespace-stripped.
    """
    client = _get_groq()
    full_messages: list[dict] = []
    if system:
        full_messages.append({"role": "system", "content": system})
    full_messages.extend(messages)

    response = client.chat.completions.create(
        model=settings.groq_model,
        messages=full_messages,
        temperature=0.1,
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content.strip()



# Constants


_VALID_CATEGORIES = {
    "billing", "shipping", "returns", "technical_support",
    "account", "product_inquiry", "complaint", "compliment", "other",
}

_VALID_SENTIMENTS = {"positive", "neutral", "negative"}


# Core analysis


def analyze_ticket(message: str, agent_reply: str | None = None) -> dict:
    """
    Send a ticket message (and optional agent reply) to the LLM for enrichment.

    Returns a dict with keys:
        category, sentiment, frustration_score, key_issue, suggested_reply
    Falls back to safe defaults on any parse / API error so the pipeline
    never crashes the background task.
    """
    context = f"Customer message:\n{message}"
    if agent_reply:
        context += f"\n\nExisting agent reply:\n{agent_reply}"

    system = (
        "You are a customer-support ticket analysis AI.\n"
        "Analyse the customer message and respond ONLY with valid JSON — "
        "no markdown fences, no commentary.\n\n"
        "Return exactly this structure:\n"
        "{\n"
        '  "category": "<billing|shipping|returns|technical_support|account|product_inquiry|complaint|compliment|other>",\n'
        '  "sentiment": "<positive|neutral|negative>",\n'
        '  "frustration_score": <float 0.0–1.0>,\n'
        '  "key_issue": "<3–7 word summary of the core problem>",\n'
        '  "suggested_reply": "<empathetic, professional 2-3 sentence agent reply>"\n'
        "}"
    )

    raw = ""
    try:
        raw = _call_groq(
            messages=[{"role": "user", "content": context}],
            system=system,
            max_tokens=512,
        )
        # Strip accidental markdown code fences the model may emit
        clean = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        result = json.loads(clean)

        return {
            "category": (
                result.get("category", "other")
                if result.get("category") in _VALID_CATEGORIES
                else "other"
            ),
            "sentiment": (
                result.get("sentiment", "neutral")
                if result.get("sentiment") in _VALID_SENTIMENTS
                else "neutral"
            ),
            "frustration_score": round(
                min(max(float(result.get("frustration_score", 0.5)), 0.0), 1.0), 3
            ),
            "key_issue": str(result.get("key_issue", ""))[:200],
            "suggested_reply": str(result.get("suggested_reply", ""))[:1000],
        }

    except json.JSONDecodeError as exc:
        logger.warning(f"JSON parse error in analyze_ticket: {exc} | raw={raw!r}")
    except Exception as exc:
        logger.error(f"analyze_ticket LLM call failed: {exc}")

    # Safe fallback — never blocks the pipeline
    return {
        "category": "other",
        "sentiment": "neutral",
        "frustration_score": 0.5,
        "key_issue": "analysis unavailable",
        "suggested_reply": (
            "Thank you for contacting us. We've received your message "
            "and a member of our team will be in touch shortly."
        ),
    }



# Single-ticket enrichment (called by background tasks in tickets.py)


def process_ticket(ticket_id: int) -> Ticket | None:
    """
    Enrich one ticket with AI analysis, persist results to SQLite,
    and upsert the ticket embedding into ChromaDB.

    Designed to be called from a FastAPI BackgroundTask — opens its own
    DB session so it is decoupled from the request session.

    Returns the updated Ticket ORM object, or None on failure.
    """
    db: Session = SessionLocal()
    try:
        ticket: Ticket | None = db.query(Ticket).filter(Ticket.id == ticket_id).first()

        if not ticket:
            logger.warning(f"process_ticket: ticket id={ticket_id} not found.")
            return None

        if ticket.processed:
            logger.debug(f"Ticket {ticket.ticket_id} already processed — skipping.")
            return ticket

        logger.info(f"Enriching ticket {ticket.ticket_id} ...")
        analysis = analyze_ticket(ticket.message, ticket.agent_reply)

        ticket.category          = analysis["category"]
        ticket.sentiment         = analysis["sentiment"]
        ticket.frustration_score = analysis["frustration_score"]
        ticket.key_issue         = analysis["key_issue"]
        ticket.suggested_reply   = analysis["suggested_reply"]
        ticket.processed         = 1

        db.commit()
        db.refresh(ticket)

        # Upsert into ChromaDB for RAG retrieval
        vector_store.upsert_ticket(
            ticket_id=ticket.ticket_id,
            message=ticket.message,
            metadata={
                "category":          ticket.category or "",
                "sentiment":         ticket.sentiment or "",
                "frustration_score": ticket.frustration_score or 0.0,
                "key_issue":         ticket.key_issue or "",
                "resolution_status": ticket.resolution_status or "open",
                "channel":           ticket.channel or "",
                "order_value":       ticket.order_value or 0.0,
                "product":           ticket.product or "",
            },
        )

        logger.info(
            f"Ticket {ticket.ticket_id} enriched — "
            f"category={ticket.category}, sentiment={ticket.sentiment}, "
            f"frustration={ticket.frustration_score:.2f}"
        )
        return ticket

    except Exception as exc:
        logger.error(f"process_ticket failed for id={ticket_id}: {exc}", exc_info=True)
        db.rollback()
        return None

    finally:
        db.close()



# Batch enrichment (called by enrich_all_tickets in tickets.py)


def process_all_unprocessed() -> int:
    """
    Find every ticket with processed=0 and enrich them concurrently.

    Uses a ThreadPoolExecutor (size = _BATCH_CONCURRENCY) so LLM I/O for
    multiple tickets overlaps.  Each worker calls process_ticket(), which
    opens its own DB session, so there are no shared-connection conflicts.

    Returns the number of tickets successfully enriched.
    """
    db: Session = SessionLocal()
    try:
        ids: list[int] = [
            row.id
            for row in db.query(Ticket.id).filter(Ticket.processed == 0).all()
        ]
    finally:
        db.close()

    if not ids:
        logger.info("process_all_unprocessed: nothing to do.")
        return 0

    logger.info(
        f"Batch enrichment starting — {len(ids)} tickets to process "
        f"(concurrency={_BATCH_CONCURRENCY})."
    )

    successes = 0
    with ThreadPoolExecutor(max_workers=_BATCH_CONCURRENCY) as pool:
        futures = {pool.submit(process_ticket, tid): tid for tid in ids}
        for future in as_completed(futures):
            tid = futures[future]
            try:
                result = future.result()
                if result is not None:
                    successes += 1
            except Exception as exc:
                logger.error(f"process_ticket raised for id={tid}: {exc}")

    logger.info(f"Batch enrichment complete — {successes}/{len(ids)} succeeded.")
    return successes



# Agent Assist  (called by insights.agent_assist endpoint)


def generate_agent_assist(message: str, similar_tickets: list[dict]) -> str:
    """
    Generate a suggested reply for a support agent.

    Uses RAG context from ChromaDB (similar resolved tickets) so the reply
    mirrors successful past resolutions.

    Parameters
    ----------
    message         : The current customer message.
    similar_tickets : List of similar ticket dicts returned by vector_store.query_similar().

    Returns
    -------
    str : Suggested reply text.
    """
    rag_context = ""
    if similar_tickets:
        lines = []
        for i, t in enumerate(similar_tickets[:3], start=1):
            issue   = t.get("key_issue", "N/A")
            snippet = t.get("message", "")[:150]
            lines.append(f"{i}. Issue: {issue}\n   Customer said: \"{snippet}\"")
        rag_context = "\n\nSimilar resolved tickets for context:\n" + "\n".join(lines)

    system = (
        "You are an expert customer support agent known for empathy and efficiency.\n"
        "Write a helpful, professional reply that directly addresses the customer's concern.\n"
        "Keep it to 2–4 sentences. Do not include placeholders like [NAME]."
    )

    user_msg = (
        f"Current customer message:\n{message}"
        f"{rag_context}\n\n"
        "Write the best agent reply:"
    )

    try:
        return _call_groq(
            messages=[{"role": "user", "content": user_msg}],
            system=system,
            max_tokens=256,
        )
    except Exception as exc:
        logger.error(f"generate_agent_assist failed: {exc}")
        return (
            "Thank you for reaching out. We're sorry to hear about your experience. "
            "A member of our team will review your case and get back to you as soon as possible."
        )



# Weekly executive report  (called by insights.weekly_report endpoint)


def generate_weekly_report(insights: dict) -> str:
    """
    Produce a markdown-formatted executive summary from aggregated KPI data.

    Parameters
    ----------
    insights : Dict matching InsightsResponse fields (from insights.get_insights()).

    Returns
    -------
    str : Markdown report text.
    """
    system = (
        "You are a senior customer support analyst preparing a weekly briefing for leadership.\n"
        "Write a concise, data-driven executive report in markdown.\n"
        "Structure: ## Summary | ## Top Issues | ## Sentiment Trends | "
        "## Revenue Risk | ## Recommendations (2–3 bullet points).\n"
        "Be precise; cite numbers from the data."
    )

    total       = insights.get("total_tickets", 0)
    processed   = insights.get("processed_tickets", 0)
    frustration = insights.get("avg_frustration", 0.0)
    res_rate    = insights.get("resolution_rate", 0.0)
    revenue     = insights.get("revenue_at_risk", 0.0)

    pct_processed = (processed / total * 100) if total else 0.0

    user_msg = (
        f"Generate a weekly support insights report from the following data:\n\n"
        f"- Total tickets this period : {total:,}\n"
        f"- AI-processed tickets      : {processed:,} ({pct_processed:.1f}%)\n"
        f"- Avg frustration score     : {frustration:.2f} / 1.00\n"
        f"- Resolution rate           : {res_rate:.1%}\n"
        f"- Revenue at risk           : ${revenue:,.2f} (high-frustration, unresolved)\n\n"
        f"Top categories:\n{json.dumps(insights.get('top_categories', []), indent=2)}\n\n"
        f"Sentiment breakdown:\n{json.dumps(insights.get('sentiment_breakdown', {}), indent=2)}\n\n"
        f"Trending issues:\n{json.dumps(insights.get('trending_issues', []), indent=2)}"
    )

    try:
        return _call_groq(
            messages=[{"role": "user", "content": user_msg}],
            system=system,
            max_tokens=1024,
        )
    except Exception as exc:
        logger.error(f"generate_weekly_report failed: {exc}")
        return (
            "## Weekly Support Report\n\n"
            "_Report generation failed — please retry or check the Groq API key._"
        )