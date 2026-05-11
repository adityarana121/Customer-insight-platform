#!/usr/bin/env python3
import argparse
import csv
import random
import uuid
from datetime import datetime, timedelta

CHANNELS = ["chat", "email", "web"]
PRODUCTS = ["SmartWatch Pro", "Wireless Earbuds", "Laptop Stand", "USB Hub", "Phone Case", "Tablet", "Keyboard", "Monitor"]
COUNTRIES = ["US", "UK", "CA", "AU", "IN", "DE", "FR", "SG"]
STATUSES = ["open", "resolved", "pending"]

MESSAGES = [
    "My order {order} hasn't arrived yet. It's been 2 weeks!",
    "I was charged twice for my purchase. Please refund the extra charge.",
    "The product I received is completely different from what I ordered.",
    "I can't log into my account. The password reset isn't working.",
    "My package was marked as delivered but I never received it.",
    "The item arrived damaged. I need a replacement immediately.",
    "I want to return this product. It doesn't work as advertised.",
    "The tracking number you provided doesn't show any updates.",
    "I ordered the wrong size. Can I exchange it?",
    "The coupon code isn't working at checkout. Please help.",
    "My payment keeps getting declined even though my card is valid.",
    "I've been waiting on hold for 2 hours. This is unacceptable.",
    "The product quality is terrible. I'm very disappointed.",
    "Your website crashed when I was placing my order. Was it charged?",
    "I received someone else's order. Please sort this out.",
    "The delivery estimate keeps changing. Very frustrating.",
    "I need an invoice for my business purchase.",
    "The subscription I cancelled is still charging me.",
    "My review was removed without explanation. Why?",
    "Great product! Just wondering about the warranty terms.",
    "Love the quality! How do I register my product?",
    "Quick question about compatibility with my other devices.",
    "The setup instructions are confusing. Can you help?",
    "When will you restock this item? It's out of stock.",
    "Can I change my delivery address after placing the order?",
]

AGENT_REPLIES = [
    "I'm sorry to hear about this. I've escalated your case to our team.",
    "Thank you for reaching out. We'll resolve this within 24 hours.",
    "I apologize for the inconvenience. A refund has been processed.",
    "We've reshipped your order. Here's your new tracking number.",
    "Your account has been unlocked. Please try again.",
    None, None, None,  # Some tickets without replies
]


def generate(rows: int, out: str):
    base_date = datetime.now() - timedelta(days=90)

    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "ticket_id", "timestamp", "customer_id", "channel",
            "message", "agent_reply", "product", "order_value",
            "customer_country", "resolution_status",
        ])
        writer.writeheader()

        for i in range(rows):
            ts = base_date + timedelta(
                days=random.randint(0, 89),
                hours=random.randint(0, 23),
                minutes=random.randint(0, 59),
            )
            order_id = f"ORD-{random.randint(100000, 999999)}"
            msg = random.choice(MESSAGES).format(order=order_id)
            status = random.choices(STATUSES, weights=[0.4, 0.45, 0.15])[0]
            reply = random.choice(AGENT_REPLIES)
            if status == "resolved" and reply is None:
                reply = "This has been resolved. Thank you for your patience."

            writer.writerow({
                "ticket_id": f"TKT-{uuid.uuid4().hex[:8].upper()}",
                "timestamp": ts.isoformat(),
                "customer_id": f"CUST-{random.randint(1000, 9999)}",
                "channel": random.choice(CHANNELS),
                "message": msg,
                "agent_reply": reply,
                "product": random.choice(PRODUCTS),
                "order_value": round(random.uniform(15.0, 500.0), 2),
                "customer_country": random.choice(COUNTRIES),
                "resolution_status": status,
            })

    print(f"Generated {rows} tickets → {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=200)
    parser.add_argument("--out", default="tickets.csv")
    args = parser.parse_args()
    generate(args.rows, args.out)