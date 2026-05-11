import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

API_BASE = "http://localhost:8000"

st.set_page_config(
    page_title="Support Insights",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Sidebar ----------
with st.sidebar:
    st.title("Support Insights")
    st.caption("AI-Powered Customer Support Analytics")
    st.divider()
    page = st.radio(
        "Navigate",
        ["Dashboard", "Ticket Explorer", "Agent Assist", "Upload Tickets"],
        label_visibility="collapsed",
    )
    st.divider()
    api_url = st.text_input("API", value=API_BASE)
    st.caption(f"API: {api_url}")


def fetch_insights():
    try:
        r = requests.get(f"{api_url}/insights/", timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"Cannot reach API: {e}")
        return None


def fetch_tickets(limit=200, **filters):
    try:
        params = {"limit": limit, **{k: v for k, v in filters.items() if v}}
        r = requests.get(f"{api_url}/tickets/", params=params, timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"Cannot fetch tickets: {e}")
        return []


#  DASHBOARD 
if page == "Dashboard":
    st.title("Support Dashboard")
    st.caption(f"Last refreshed: {datetime.now().strftime('%H:%M:%S')}")

    insights = fetch_insights()
    if not insights:
        st.stop()

    # KPI row
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total Tickets", f"{insights['total_tickets']:,}")
    col2.metric("Processed", f"{insights['processed_tickets']:,}")
    col3.metric(
        "Avg Frustration",
        f"{insights['avg_frustration']:.2f}",
        delta=f"{'⚠️ High' if insights['avg_frustration'] > 0.6 else '✅ OK'}",
        delta_color="off",
    )
    col4.metric(
        "Resolution Rate",
        f"{insights['resolution_rate']:.1%}",
        delta=f"{'Low' if insights['resolution_rate'] < 0.7 else 'Good'}",
        delta_color="off",
    )
    col5.metric("Revenue at Risk", f"${insights['revenue_at_risk']:,.0f}")

    st.divider()

    col_left, col_right = st.columns(2)

    with col_left:
        # Top categories bar chart
        if insights["top_categories"]:
            df_cat = pd.DataFrame(insights["top_categories"])
            fig = px.bar(
                df_cat,
                x="count",
                y="category",
                orientation="h",
                title="Top Issue Categories",
                color="count",
                color_continuous_scale="Blues",
            )
            fig.update_layout(showlegend=False, coloraxis_showscale=False, height=350)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No category data yet. Upload and process some tickets.")

    with col_right:
        # Sentiment donut
        if insights["sentiment_breakdown"]:
            labels = list(insights["sentiment_breakdown"].keys())
            values = list(insights["sentiment_breakdown"].values())
            colors = {"positive": "#22c55e", "neutral": "#94a3b8", "negative": "#ef4444"}
            fig2 = go.Figure(
                go.Pie(
                    labels=labels,
                    values=values,
                    hole=0.5,
                    marker_colors=[colors.get(l, "#64748b") for l in labels],
                )
            )
            fig2.update_layout(title="Sentiment Distribution", height=350)
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("No sentiment data yet.")

    # Trending issues
    if insights["trending_issues"]:
        st.subheader("Top Recurring Issues")
        df_issues = pd.DataFrame(insights["trending_issues"])
        for _, row in df_issues.iterrows():
            with st.expander(f"{row['issue'][:80]}... — {row['count']} tickets"):
                st.write(row["issue"])

    # Weekly report
    with st.expander("Generate Weekly Executive Report"):
        if st.button("Generate Report"):
            with st.spinner("Generating with LLM..."):
                try:
                    r = requests.get(f"{api_url}/insights/report/weekly", timeout=30)
                    data = r.json()
                    st.markdown(data["report"])
                    st.caption(f"Generated at: {data['generated_at']}")
                except Exception as e:
                    st.error(f"Report generation failed: {e}")


#  TICKET EXPLORER 
elif page == "Ticket Explorer":
    st.title("Ticket Explorer")

    col1, col2, col3 = st.columns(3)
    with col1:
        cat_filter = st.selectbox(
            "Category",
            ["All", "Shipping & Delivery", "Payment & Billing", "Returns & Refunds",
             "Product Quality", "Account & Login", "Technical Support", "Order Management",
             "Customer Service", "Other"],
        )
    with col2:
        sent_filter = st.selectbox("Sentiment", ["All", "positive", "neutral", "negative"])
    with col3:
        status_filter = st.selectbox("Status", ["All", "open", "resolved", "pending"])

    filters = {
        "category": None if cat_filter == "All" else cat_filter,
        "sentiment": None if sent_filter == "All" else sent_filter,
        "resolution_status": None if status_filter == "All" else status_filter,
    }

    tickets = fetch_tickets(limit=200, **filters)
    if tickets:
        df = pd.DataFrame(tickets)
        df["timestamp"] = pd.to_datetime(df["timestamp"])

        # Frustration heatmap by category
        if "category" in df.columns and "frustration_score" in df.columns:
            processed = df[df["processed"] == 1]
            if not processed.empty:
                avg_frust = processed.groupby("category")["frustration_score"].mean().reset_index()
                fig = px.bar(
                    avg_frust.sort_values("frustration_score", ascending=False),
                    x="category",
                    y="frustration_score",
                    title="Avg Frustration by Category",
                    color="frustration_score",
                    color_continuous_scale="RdYlGn_r",
                    range_color=[0, 1],
                )
                fig.update_layout(height=300)
                st.plotly_chart(fig, use_container_width=True)

        # Ticket table
        display_cols = ["ticket_id", "channel", "category", "sentiment",
                        "frustration_score", "resolution_status", "order_value"]
        available = [c for c in display_cols if c in df.columns]
        st.dataframe(
            df[available].sort_values("frustration_score", ascending=False, na_position="last"),
            use_container_width=True,
            height=400,
        )

        # Detail view
        selected_id = st.selectbox("View ticket detail", df["ticket_id"].tolist())
        if selected_id:
            row = df[df["ticket_id"] == selected_id].iloc[0]
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f"**Message:**\n\n{row['message']}")
                if row.get("agent_reply"):
                    st.markdown(f"**Agent Reply:**\n\n{row['agent_reply']}")
            with c2:
                st.markdown(f"**AI Suggested Reply:**\n\n{row.get('suggested_reply', '*(not yet processed)*')}")
                st.markdown(f"**Key Issue:** {row.get('key_issue', '-')}")
                st.markdown(f"**Category:** {row.get('category', '-')}")
                st.markdown(f"**Frustration:** {row.get('frustration_score', '-')}")
    else:
        st.info("No tickets found. Try uploading some tickets first.")


#  AGENT ASSIST 
elif page == "Agent Assist":
    st.title("Agent Assist")
    st.caption("Paste a customer message to get an AI-powered reply suggestion using RAG over resolved tickets.")

    message = st.text_area("Customer Message", height=150,
                           placeholder="e.g. My order has not arrived and it's been 3 weeks...")

    if st.button("Generate Reply Suggestion", type="primary") and message:
        with st.spinner("Querying similar tickets and generating reply..."):
            try:
                r = requests.post(
                    f"{api_url}/insights/agent-assist",
                    json={"message": message},
                    timeout=30,
                )
                data = r.json()
                st.success("Suggested Reply")
                st.write(data["suggested_reply"])
                if data.get("context_sources"):
                    with st.expander(f"📚 Based on {data['similar_tickets_used']} similar resolved tickets"):
                        for src in data["context_sources"]:
                            st.markdown(f"- {src}")
            except Exception as e:
                st.error(f"Agent assist failed: {e}")


#  UPLOAD TICKETS 
elif page == "Upload Tickets":
    st.title("Upload Tickets")

    tab1, tab2 = st.tabs(["CSV Upload", "Manual Entry"])

    with tab1:
        st.markdown("""
        **CSV format** (required columns: `message`; optional: `ticket_id`, `customer_id`, `channel`,
        `agent_reply`, `product`, `order_value`, `customer_country`, `resolution_status`)
        """)
        uploaded = st.file_uploader("Choose CSV file", type=["csv"])
        if uploaded and st.button("Upload & Process", type="primary"):
            with st.spinner("Uploading..."):
                try:
                    r = requests.post(
                        f"{api_url}/tickets/bulk",
                        files={"file": (uploaded.name, uploaded.getvalue(), "text/csv")},
                        timeout=60,
                    )
                    data = r.json()
                    st.success(f"{data['created']} tickets created, {data['skipped']} skipped.")
                    st.info("AI enrichment is running in the background. Refresh Dashboard in ~30s.")
                except Exception as e:
                    st.error(f"Upload failed: {e}")

        if st.button("Generate Sample CSV"):
            import io, csv, random, uuid
            from datetime import datetime, timedelta
            messages = [
                "My order hasn't arrived after 2 weeks.",
                "I was charged twice for my purchase.",
                "The item arrived damaged.",
                "Can't log in to my account.",
                "I love this product! Works perfectly.",
                "The return process is very confusing.",
            ]
            buf = io.StringIO()
            writer = csv.DictWriter(buf, fieldnames=["ticket_id","channel","message","order_value","resolution_status","customer_country"])
            writer.writeheader()
            for _ in range(20):
                writer.writerow({
                    "ticket_id": f"TKT-{uuid.uuid4().hex[:6].upper()}",
                    "channel": random.choice(["chat","email","web"]),
                    "message": random.choice(messages),
                    "order_value": round(random.uniform(20, 400), 2),
                    "resolution_status": random.choice(["open","resolved","pending"]),
                    "customer_country": random.choice(["US","UK","IN","CA"]),
                })
            st.download_button("Download Sample CSV", buf.getvalue(), "sample_tickets.csv", "text/csv")

    with tab2:
        with st.form("manual_ticket"):
            message = st.text_area("Message *", height=100)
            c1, c2 = st.columns(2)
            channel = c1.selectbox("Channel", ["web", "chat", "email"])
            status = c2.selectbox("Status", ["open", "pending", "resolved"])
            product = c1.text_input("Product")
            order_val = c2.number_input("Order Value ($)", min_value=0.0, step=1.0)
            submitted = st.form_submit_button("Submit Ticket", type="primary")

        if submitted and message:
            try:
                r = requests.post(
                    f"{api_url}/tickets/",
                    json={
                        "message": message,
                        "channel": channel,
                        "resolution_status": status,
                        "product": product or None,
                        "order_value": order_val or None,
                    },
                    timeout=10,
                )
                data = r.json()
                st.success(f"Ticket {data['ticket_id']} created. AI enrichment running in background.")
            except Exception as e:
                st.error(f"Failed: {e}")