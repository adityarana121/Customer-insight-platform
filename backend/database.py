from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime
from config import settings

engine = create_engine(settings.database_url, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class Ticket(Base):
    __tablename__ = "tickets"

    id = Column(Integer, primary_key=True, index=True)
    ticket_id = Column(String, unique=True, index=True)
    timestamp = Column(DateTime, default=datetime.utcnow)
    customer_id = Column(String, nullable=True)
    channel = Column(String, nullable=True)
    message = Column(Text)
    agent_reply = Column(Text, nullable=True)
    product = Column(String, nullable=True)
    order_value = Column(Float, nullable=True)
    customer_country = Column(String, nullable=True)
    resolution_status = Column(String, default="open")

    # AI enriched fields
    category = Column(String, nullable=True)
    sentiment = Column(String, nullable=True)
    frustration_score = Column(Float, nullable=True)
    suggested_reply = Column(Text, nullable=True)
    key_issue = Column(String, nullable=True)
    processed = Column(Integer, default=0)


def init_db():
    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()