import csv
import io
import uuid
import logging
from typing import Optional, List
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, BackgroundTasks, Query
from sqlalchemy.orm import Session
from database import get_db, Ticket
from schemas import TicketCreate, TicketResponse
import ai_pipeline

router = APIRouter(prefix="/tickets", tags=["tickets"])
logger = logging.getLogger(__name__)


@router.post("/", response_model=TicketResponse)
def create_ticket(
    ticket: TicketCreate,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    """Create a single ticket and enrich asynchronously."""
    if not ticket.ticket_id:
        ticket.ticket_id = f"TKT-{uuid.uuid4().hex[:8].upper()}"

    # model_dump() replaces the deprecated .dict() in Pydantic v2
    db_ticket = Ticket(**ticket.model_dump())
    db.add(db_ticket)
    db.commit()
    db.refresh(db_ticket)

    background_tasks.add_task(enrich_ticket, db_ticket.id)
    return db_ticket


@router.get("/", response_model=List[TicketResponse])
def list_tickets(
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=500),
    db: Session = Depends(get_db),
):
    """List all tickets with pagination."""
    return db.query(Ticket).offset(skip).limit(limit).all()


@router.get("/{ticket_id}", response_model=TicketResponse)
def get_ticket(ticket_id: int, db: Session = Depends(get_db)):
    """Get a single ticket by its primary-key ID."""
    ticket = db.query(Ticket).filter(Ticket.id == ticket_id).first()
    if not ticket:
        raise HTTPException(status_code=404, detail="Ticket not found")
    return ticket

@router.post("/reprocess-all")
def reprocess_all(background_tasks: BackgroundTasks, db: Session = Depends(get_db)):
    """
    Reset processed=0 on ALL tickets and re-enrich them.
    Use this to recover from a batch that failed due to a bad model name.
    """
    count = db.query(Ticket).update({"processed": 0})
    db.commit()
    logger.info(f"reprocess-all: reset {count} tickets, queuing batch enrichment.")
    background_tasks.add_task(enrich_all_tickets)
    return {
        "message": f"Reset {count} tickets. AI enrichment queued.",
        "count": count,
    }

@router.post("/upload-csv/")
def upload_csv(
    file: UploadFile = File(...),
    background_tasks: BackgroundTasks = None,
    db: Session = Depends(get_db),
):
    """
    Bulk-upload tickets from a CSV file, then kick off batch AI enrichment
    for every newly inserted (unprocessed) ticket.

    Expected CSV columns (all optional except `message`):
        ticket_id, customer_id, channel, message, agent_reply,
        product, order_value, customer_country, resolution_status
    """
    try:
        contents = file.file.read().decode("utf-8")
        reader = csv.DictReader(io.StringIO(contents))

        count = 0
        for row in reader:
            raw_value = row.get("order_value", "")
            order_value: Optional[float] = None
            if raw_value:
                try:
                    order_value = float(raw_value)
                except ValueError:
                    pass

            ticket_data = {
                "ticket_id":         row.get("ticket_id") or f"TKT-{uuid.uuid4().hex[:8].upper()}",
                "customer_id":       row.get("customer_id") or None,
                "channel":           row.get("channel", "web"),
                "message":           row.get("message", ""),
                "agent_reply":       row.get("agent_reply") or None,
                "product":           row.get("product") or None,
                "order_value":       order_value,
                "customer_country":  row.get("customer_country") or None,
                "resolution_status": row.get("resolution_status", "open"),
            }

            if not ticket_data["message"]:
                logger.warning(f"Skipping row with empty message: {row}")
                continue

            db_ticket = Ticket(**ticket_data)
            db.add(db_ticket)
            count += 1

        db.commit()
        logger.info(f"CSV upload: {count} tickets inserted.")

        # Enrich all unprocessed tickets in the background
        if background_tasks and count > 0:
            background_tasks.add_task(enrich_all_tickets)

        return {"message": f"Uploaded {count} tickets. AI enrichment queued.", "count": count}

    except Exception as exc:
        logger.error(f"CSV upload error: {exc}", exc_info=True)
        raise HTTPException(status_code=400, detail=str(exc))


@router.put("/{ticket_id}", response_model=TicketResponse)
def update_ticket(ticket_id: int, updates: TicketCreate, db: Session = Depends(get_db)):
    """Update ticket fields."""
    ticket = db.query(Ticket).filter(Ticket.id == ticket_id).first()
    if not ticket:
        raise HTTPException(status_code=404, detail="Ticket not found")

    for key, value in updates.model_dump(exclude_unset=True).items():
        setattr(ticket, key, value)

    db.commit()
    db.refresh(ticket)
    return ticket


@router.post("/{ticket_id}/reprocess", response_model=TicketResponse)
def reprocess_ticket(ticket_id: int, background_tasks: BackgroundTasks, db: Session = Depends(get_db)):
    """
    Force re-enrichment of a single ticket (resets processed=0 then queues the task).
    Useful for retrying failed enrichments or refreshing stale analysis.
    """
    ticket = db.query(Ticket).filter(Ticket.id == ticket_id).first()
    if not ticket:
        raise HTTPException(status_code=404, detail="Ticket not found")

    ticket.processed = 0
    db.commit()
    db.refresh(ticket)

    background_tasks.add_task(enrich_ticket, ticket.id)
    return ticket



# Background task helpers


def enrich_ticket(ticket_id: int) -> None:
    """
    Background task: enrich a single ticket with AI.
    process_ticket() handles its own DB session and ChromaDB upsert.
    """
    logger.info(f"Background enrichment triggered for ticket id={ticket_id}")
    result = ai_pipeline.process_ticket(ticket_id)
    if result is None:
        logger.error(f"Enrichment returned None for ticket id={ticket_id}")


def enrich_all_tickets() -> None:
    """
    Background task: enrich every unprocessed ticket.
    Called after a bulk CSV upload.
    """
    logger.info("Batch enrichment task started.")
    try:
        count = ai_pipeline.process_all_unprocessed()
        logger.info(f"Batch enrichment task finished — {count} tickets enriched.")
    except Exception as exc:
        logger.error(f"Batch enrichment task failed: {exc}", exc_info=True)