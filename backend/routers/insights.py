import logging
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from sqlalchemy import func, case
from database import get_db, Ticket
from schemas import InsightsResponse, AgentAssistRequest
import ai_pipeline
import vector_store

router = APIRouter(prefix="/insights", tags=["insights"])
logger = logging.getLogger(__name__)


@router.get("/", response_model=InsightsResponse)
def get_insights(db: Session = Depends(get_db)):
    total = db.query(func.count(Ticket.id)).scalar() or 0
    processed = db.query(func.count(Ticket.id)).filter(Ticket.processed == 1).scalar() or 0

    avg_frustration = (
        db.query(func.avg(Ticket.frustration_score))
        .filter(Ticket.frustration_score.isnot(None))
        .scalar()
        or 0.0
    )

    resolved_count = (
        db.query(func.count(Ticket.id))
        .filter(Ticket.resolution_status == "resolved")
        .scalar()
        or 0
    )
    resolution_rate = resolved_count / total if total > 0 else 0.0

    # Top categories
    category_rows = (
        db.query(Ticket.category, func.count(Ticket.id).label("count"))
        .filter(Ticket.category.isnot(None))
        .group_by(Ticket.category)
        .order_by(func.count(Ticket.id).desc())
        .limit(8)
        .all()
    )
    top_categories = [{"category": r.category, "count": r.count} for r in category_rows]

    # Sentiment breakdown
    sentiment_rows = (
        db.query(Ticket.sentiment, func.count(Ticket.id).label("count"))
        .filter(Ticket.sentiment.isnot(None))
        .group_by(Ticket.sentiment)
        .all()
    )
    sentiment_breakdown = {r.sentiment: r.count for r in sentiment_rows}

    # Trending issues (key_issue frequency)
    issue_rows = (
        db.query(Ticket.key_issue, func.count(Ticket.id).label("count"))
        .filter(Ticket.key_issue.isnot(None))
        .group_by(Ticket.key_issue)
        .order_by(func.count(Ticket.id).desc())
        .limit(5)
        .all()
    )
    trending_issues = [{"issue": r.key_issue, "count": r.count} for r in issue_rows]

    # Revenue at risk: high-frustration unresolved tickets
    revenue_at_risk = (
        db.query(func.coalesce(func.sum(Ticket.order_value), 0))
        .filter(
            Ticket.frustration_score >= 0.7,
            Ticket.resolution_status != "resolved",
            Ticket.order_value.isnot(None),
        )
        .scalar()
        or 0.0
    )

    return InsightsResponse(
        total_tickets=total,
        processed_tickets=processed,
        avg_frustration=round(float(avg_frustration), 3),
        resolution_rate=round(resolution_rate, 3),
        top_categories=top_categories,
        sentiment_breakdown=sentiment_breakdown,
        trending_issues=trending_issues,
        revenue_at_risk=round(float(revenue_at_risk), 2),
    )


@router.post("/agent-assist")
def agent_assist(request: AgentAssistRequest, db: Session = Depends(get_db)):
    similar = vector_store.query_similar(request.message, n_results=3)
    reply = ai_pipeline.generate_agent_assist(request.message, similar)
    return {
        "suggested_reply": reply,
        "similar_tickets_used": len(similar),
        "context_sources": [t.get("key_issue", "") for t in similar],
    }


@router.get("/report/weekly")
def weekly_report(db: Session = Depends(get_db)):
    insights_data = get_insights(db)
    report = ai_pipeline.generate_weekly_report(insights_data.model_dump())
    return {"report": report, "generated_at": __import__("datetime").datetime.utcnow().isoformat()}
