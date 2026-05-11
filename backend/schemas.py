from pydantic import BaseModel
from typing import Optional
from datetime import datetime


class TicketCreate(BaseModel):
    ticket_id: Optional[str] = None
    customer_id: Optional[str] = None
    channel: Optional[str] = "web"
    message: str
    agent_reply: Optional[str] = None
    product: Optional[str] = None
    order_value: Optional[float] = None
    customer_country: Optional[str] = None
    resolution_status: Optional[str] = "open"


class TicketResponse(BaseModel):
    id: int
    ticket_id: str
    timestamp: datetime
    customer_id: Optional[str]
    channel: Optional[str]
    message: str
    agent_reply: Optional[str]
    product: Optional[str]
    order_value: Optional[float]
    customer_country: Optional[str]
    resolution_status: str
    category: Optional[str]
    sentiment: Optional[str]
    frustration_score: Optional[float]
    suggested_reply: Optional[str]
    key_issue: Optional[str]
    processed: int

    class Config:
        from_attributes = True


class AgentAssistRequest(BaseModel):
    ticket_id: Optional[int] = None
    message: str


class InsightsResponse(BaseModel):
    total_tickets: int
    processed_tickets: int
    avg_frustration: float
    resolution_rate: float
    top_categories: list
    sentiment_breakdown: dict
    trending_issues: list
    revenue_at_risk: float