from contextlib import contextmanager
from datetime import datetime, time, timedelta
import random
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from database import ROLES, SessionLocal, User, init_db
from security import (
    PERMISSIONS,
    authenticate_user,
    create_user,
    has_permission,
)
from services import (
    delete_transaction,
    get_transaction,
    ingest_valid_rows,
    split_valid_items,
    update_transaction,
    get_analytics_summary,
    get_customer_features_from_db,
    get_daily_series_from_db,
    get_product_features_from_db,
    ingest_transaction,
    ingest_transactions_batch,
    load_ml_models,
    log_prediction,
    parse_transactions_csv_bytes,
    predict_customer_return_from_db,
    predict_product_risk_from_db,
    query_predictions,
    query_transactions,
    serialize_transaction,
)

st.set_page_config(
    page_title="Sales Manager AI Dashboard",
    page_icon="📈",
    layout="wide",
)

# Initialize database tables once at startup
init_db()


@contextmanager
def get_db_session():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ----------------- AUTHENTICATION GATE -----------------
def _logout():
    st.session_state.pop("user_id", None)
    st.rerun()


def _current_user():
    """Re-read the user from the DB on every run so role changes / deactivation apply immediately."""
    uid = st.session_state.get("user_id")
    if uid is None:
        return None
    with get_db_session() as db:
        u = db.get(User, uid)
        if u is None or not u.is_active:
            st.session_state.pop("user_id", None)
            return None
        return {"id": u.id, "name": u.name, "email": u.email, "role": u.role}


user = _current_user()
if user is None:
    st.title("📈 Sales Manager AI Dashboard")
    st.caption("Please sign in to continue.")
    login_tab, register_tab = st.tabs(["🔐 Sign in", "📝 Register"])
    with login_tab:
        with st.form("login_form"):
            email = st.text_input("Email")
            password = st.text_input("Password", type="password")
            if st.form_submit_button("Sign in", use_container_width=True):
                with get_db_session() as db:
                    u = authenticate_user(db, email, password)
                    uid = u.id if u else None
                if uid is None:
                    st.error("Incorrect email or password.")
                else:
                    st.session_state["user_id"] = uid
                    st.rerun()
    with register_tab:
        st.caption("New accounts start as **Analyst** (read-only). An admin can promote you. "
                   "The very first account created becomes Admin.")
        with st.form("register_form"):
            r_name = st.text_input("Full name")
            r_email = st.text_input("Email ", key="reg_email")
            r_pw = st.text_input("Password (8+ chars, letter + digit)", type="password", key="reg_pw")
            if st.form_submit_button("Create account", use_container_width=True):
                try:
                    with get_db_session() as db:
                        new_user = create_user(db, name=r_name, email=r_email, password=r_pw)
                        new_id, new_role = new_user.id, new_user.role
                    st.session_state["user_id"] = new_id
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
    st.stop()


def can(permission: str) -> bool:
    return permission in PERMISSIONS.get(user["role"], set())


ROLE_BADGE = {"admin": "🛡️ Admin", "manager": "📊 Sales Manager", "analyst": "🔎 Analyst (read-only)"}


@st.cache_resource
def load_cached_models():
    try:
        return load_ml_models()
    except Exception as e:
        return {"error": str(e)}


models = load_cached_models()
has_local_models = "error" not in models

st.title("📈 Sales Manager AI Dashboard")
st.markdown("Real-time data ingestion, persistent database storage & retrieval, and ML decision support")

# Live summary in sidebar
with get_db_session() as db:
    live_summary = get_analytics_summary(db)

st.sidebar.markdown(f"**{user['name']}**  \n{user['email']}  \n{ROLE_BADGE[user['role']]}")
if st.sidebar.button("🚪 Sign out"):
    _logout()
st.sidebar.markdown("---")

if has_local_models:
    st.sidebar.success("🟢 ML Models: Loaded & Ready")
else:
    st.sidebar.error(f"🔴 Model Loading Error: {models.get('error')}")

st.sidebar.success("🗄️ Database: Connected")
st.sidebar.metric("Stored Transactions", f"{live_summary['total_transactions']:,}")
st.sidebar.metric("Flagged Anomalies", f"{live_summary['anomalous_transactions']:,}")
st.sidebar.metric("Purchase Revenue", f"£{live_summary['total_purchase_revenue']:,.2f}")
if st.sidebar.button("🔄 Refresh Dashboard Data"):
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.caption("Connected to persistent SQL database. All API & UI data is shared.")

# Top-level live KPI bar
kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
kpi1.metric("Total Records", f"{live_summary['total_transactions']:,}")
kpi2.metric("Purchase Revenue", f"£{live_summary['total_purchase_revenue']:,.2f}")
kpi3.metric("Credit / Refunds", f"£{live_summary['total_credit_volume']:,.2f}")
kpi4.metric(
    "Cancellations",
    f"{live_summary['cancelled_transactions']:,}",
    delta=f"{live_summary['cancellation_rate'] * 100:.1f}% rate",
    delta_color="inverse",
)
kpi5.metric("Unique Products / Customers", f"{live_summary['unique_products']} / {live_summary['unique_customers']}")

tab_names = [
    "⚡ Real-Time Data Ingestion",
    "🗄️ Stored Data Explorer",
    "🛡️ Product & Customer Risk",
    "📈 Sales & Cancellation Forecasts",
    "⚠️ Anomaly Detection",
    "💰 Financial Impact",
]
if can("manage_users"):
    tab_names.append("👥 User Management")
tabs = st.tabs(tab_names)

# ----------------- TAB 1: REAL-TIME INGESTION -----------------
with tabs[0]:
    if not can("write"):
        st.info("🔒 Your role (Analyst) is read-only. Ask an admin for the Sales Manager role to ingest data.")
    else:
        st.subheader("Ingest Real-Time Sales Data into Database")
        col_form, col_bulk = st.columns([3, 2])

        with col_form:
            st.markdown("### ➕ Send Live Transaction")
            with st.form("realtime_tx_form", clear_on_submit=False):
                c1, c2, c3 = st.columns(3)
                inv_no = c1.text_input("Invoice No", value=f"INV-{datetime.now().strftime('%H%M%S')}")
                stock_code = c2.text_input("Stock Code", value="85123A")
                cust_id = c3.text_input("Customer ID (optional)", value="17850")

                c4, c5, c6 = st.columns(3)
                description = c4.text_input("Description", value="WHITE HANGING HEART T-LIGHT HOLDER")
                quantity = c5.number_input("Quantity (negative for return/cancel)", value=6.0, step=1.0)
                unit_price = c6.number_input("Unit Price (£)", value=2.55, min_value=0.0, step=0.5)

                c7, c8, c9 = st.columns(3)
                country = c7.text_input("Country", value="United Kingdom")
                tx_date = c8.date_input("Invoice Date", value=datetime.now().date())
                tx_time = c9.time_input("Invoice Time", value=datetime.now().time().replace(microsecond=0))

                submitted = st.form_submit_button("💾 Store Real-Time Transaction", use_container_width=True)

            if submitted:
                if not inv_no.strip() or not stock_code.strip():
                    st.error("Invoice No and Stock Code are required.")
                else:
                    dt = datetime.combine(tx_date, tx_time)
                    saved = None
                    try:
                      with get_db_session() as db:
                        rec = ingest_transaction(
                            db,
                            invoice_no=inv_no,
                            stock_code=stock_code,
                            description=description,
                            quantity=quantity,
                            unit_price=unit_price,
                            invoice_date=dt,
                            customer_id=cust_id or None,
                            country=country,
                            models=models if has_local_models else None,
                            user_id=user["id"],
                        )
                        saved = serialize_transaction(rec)
                    except ValueError as exc:
                        st.error(f"Transaction rejected: {exc}")

                    if saved is None:
                        pass
                    elif saved["is_anomaly"]:
                        st.warning(
                            f"⚠️ Stored Transaction ID #{saved['id']} — **Flagged as Unusual** "
                            f"(Anomaly Score: {saved['anomaly_score']})"
                        )
                    else:
                        st.success(
                            f"✅ Stored Transaction ID #{saved['id']} | "
                            f"Total: £{saved['total_amount']:,.2f} | Normal Transaction"
                        )
                    if saved is not None:
                        st.json(saved)

        with col_bulk:
            st.markdown("### 🚀 Simulate Stream & Bulk CSV")
            st.caption("Quickly feed sample real-time transactions or upload a CSV dataset.")
            sample_count = st.number_input("Sample batch size", min_value=1, max_value=100, value=10, step=5)
            if st.button("⚡ Stream Sample Real-Time Batch", use_container_width=True):
                catalog = [
                    ("85123A", "WHITE HANGING HEART T-LIGHT HOLDER", 2.55),
                    ("22423", "REGENCY CAKESTAND 3 TIER", 12.75),
                    ("47566", "PARTY BUNTING", 4.95),
                    ("20725", "LUNCH BAG RED RETROSPOT", 1.65),
                    ("22720", "SET OF 3 CAKE TINS PANTRY DESIGN", 4.95),
                ]
                customers = ["17850", "13047", "12583", "15311", "14527"]
                countries = ["United Kingdom", "France", "Germany", "Netherlands"]
                now = datetime.now()
                batch_items = []
                for idx in range(int(sample_count)):
                    sc, desc, price = random.choice(catalog)
                    is_cancel = random.random() < 0.15
                    qty = -random.randint(1, 10) if is_cancel else random.randint(1, 24)
                    inv = f"C{random.randint(540000, 599999)}" if is_cancel else str(random.randint(540000, 599999))
                    batch_items.append({
                        "invoice_no": inv,
                        "stock_code": sc,
                        "description": desc,
                        "quantity": float(qty),
                        "unit_price": float(price),
                        "invoice_date": now - timedelta(minutes=idx * 7),
                        "customer_id": random.choice(customers),
                        "country": random.choice(countries),
                    })

                with get_db_session() as db:
                    recs = ingest_transactions_batch(
                        db,
                        batch_items,
                        models=models if has_local_models else None,
                        user_id=user["id"],
                    )
                    anom_cnt = sum(1 for r in recs if r.is_anomaly)
                st.success(f"Stored {len(recs)} real-time records ({anom_cnt} anomalies flagged).")
                st.rerun()

            st.markdown("---")
            uploaded_csv = st.file_uploader("Upload Transactions CSV", type=["csv"])
            if uploaded_csv is not None:
                try:
                    raw_csv = uploaded_csv.getvalue()
                    items = parse_transactions_csv_bytes(raw_csv)
                    valid_rows, row_errors = split_valid_items(items)
                    st.info(f"{len(valid_rows):,} valid rows ready to store; {len(row_errors):,} invalid rows will be skipped.")
                    if row_errors:
                        with st.expander("Show skipped rows"):
                            st.write(row_errors[:50])
                    if valid_rows and st.button("📥 Import CSV into Database", use_container_width=True):
                        with get_db_session() as db:
                            recs = ingest_valid_rows(
                                db,
                                valid_rows,
                                models=models if has_local_models else None,
                                user_id=user["id"],
                            )
                        st.success(f"Imported {len(recs):,} transactions into database!")
                        st.rerun()
                except Exception as e:
                    st.error(f"Failed to parse CSV: {e}")

# ----------------- TAB 2: STORED DATA EXPLORER -----------------
with tabs[1]:
    st.subheader("Retrieve & Query Stored Data Anytime")
    f1, f2, f3, f4 = st.columns(4)
    q_stock = f1.text_input("Filter Stock Code", value="")
    q_cust = f2.text_input("Filter Customer ID", value="")
    q_inv = f3.text_input("Filter Invoice No", value="")
    q_country = f4.text_input("Filter Country", value="")

    f5, f6, f7, f8 = st.columns(4)
    cancel_filter = f5.selectbox("Cancelled Status", ["All", "Cancelled Only", "Active Only"])
    anom_filter = f6.selectbox("Anomaly Status", ["All", "Anomalies Only", "Normal Only"])
    use_date_range = f7.checkbox("Filter by Date Range", value=False)
    row_limit = f8.number_input("Max Rows", min_value=10, max_value=1000, value=100, step=50)

    start_dt = end_dt = None
    if use_date_range:
        d1, d2 = st.columns(2)
        s_date = d1.date_input("Start Date", value=(datetime.now() - timedelta(days=30)).date())
        e_date = d2.date_input("End Date", value=datetime.now().date())
        start_dt = datetime.combine(s_date, time.min)
        end_dt = datetime.combine(e_date, time.max)

    is_cancelled_arg = True if cancel_filter == "Cancelled Only" else (False if cancel_filter == "Active Only" else None)
    is_anomaly_arg = True if anom_filter == "Anomalies Only" else (False if anom_filter == "Normal Only" else None)

    with get_db_session() as db:
        total_found, rows = query_transactions(
            db,
            stock_code=q_stock or None,
            customer_id=q_cust or None,
            invoice_no=q_inv or None,
            country=q_country or None,
            is_cancelled=is_cancelled_arg,
            is_anomaly=is_anomaly_arg,
            start_date=start_dt,
            end_date=end_dt,
            limit=int(row_limit),
            offset=0,
        )
        records_data = [serialize_transaction(r) for r in rows]

    st.write(f"Showing **{len(records_data)}** of **{total_found:,}** matching records in database.")
    if records_data:
        df_results = pd.DataFrame(records_data)
        st.dataframe(df_results, use_container_width=True)
        csv_bytes = df_results.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Retrieved Data (CSV)",
            data=csv_bytes,
            file_name="retrieved_sales_transactions.csv",
            mime="text/csv",
        )
    else:
        st.info("No matching transactions found. Ingest data in the 'Real-Time Data Ingestion' tab or via the FastAPI `/transactions` endpoint.")

    if can("write"):
        st.markdown("---")
        st.markdown("### ✏️ Correct or Remove a Transaction")
        e1, e2, e3 = st.columns(3)
        edit_id = e1.number_input("Transaction ID", min_value=1, step=1, key="edit_id")
        with get_db_session() as db:
            current_tx = get_transaction(db, int(edit_id))
            current = serialize_transaction(current_tx) if current_tx else None
        if current is None:
            st.caption("No transaction with that ID.")
        else:
            new_qty = e2.number_input("Quantity", value=float(current["quantity"]), key=f"eq_{edit_id}")
            new_price = e3.number_input("Unit Price (£)", value=float(current["unit_price"]), min_value=0.0, key=f"ep_{edit_id}")
            b1, b2 = st.columns(2)
            if b1.button("💾 Update Transaction", use_container_width=True):
                try:
                    with get_db_session() as db:
                        tx = get_transaction(db, int(edit_id))
                        upd = update_transaction(db, tx, quantity=new_qty, unit_price=new_price,
                                                 models=models if has_local_models else None)
                        res = serialize_transaction(upd)
                    st.success(f"Updated #{res['id']} — total £{res['total_amount']:,.2f}"
                               f"{' (flagged unusual)' if res['is_anomaly'] else ''}")
                except ValueError as exc:
                    st.error(f"Update rejected: {exc}")
            if can("delete"):
                confirm = b2.checkbox("Confirm delete", key=f"cd_{edit_id}")
                if b2.button("🗑️ Delete Transaction", use_container_width=True, disabled=not confirm):
                    with get_db_session() as db:
                        delete_transaction(db, get_transaction(db, int(edit_id)))
                    st.success(f"Deleted transaction #{edit_id}")
                    st.rerun()
            else:
                b2.caption("Deleting requires the Admin role.")

    st.markdown("---")
    st.markdown("### 🧾 Saved Prediction Audit Logs")
    st.caption("Showing all users' predictions." if can("predict") else "Showing your own predictions.")
    with get_db_session() as db:
        pred_total, pred_logs = query_predictions(db, limit=50, user_id=None if can("predict") else user["id"])
    if pred_logs:
        st.caption(f"Total prediction logs stored: {pred_total:,}")
        st.dataframe(pd.DataFrame(pred_logs), use_container_width=True)
    else:
        st.caption("No prediction logs recorded yet.")

# ----------------- TAB 3: PRODUCT & CUSTOMER RISK -----------------
with tabs[2]:
    if not can("predict"):
        st.info("🔒 Running risk predictions requires the Sales Manager or Admin role.")
    else:
        col_prod, col_cust = st.columns(2)

        with col_prod:
            st.subheader("📦 Product Return Risk")
            prod_mode = st.radio(
                "Product Data Source",
                ["Live from Database", "Manual Input"],
                horizontal=True,
                key="prod_mode",
            )
            if prod_mode == "Live from Database":
                with get_db_session() as db:
                    prod_df = get_product_features_from_db(db)
                if prod_df.empty:
                    st.info("No product transactions stored in DB yet.")
                else:
                    selected_stock = st.selectbox(
                        "Select Stored Stock Code",
                        options=prod_df["StockCode"].tolist(),
                    )
                    if st.button("Predict Stored Product Risk"):
                        if not has_local_models:
                            st.error("Models not available.")
                        else:
                            with get_db_session() as db:
                                res = predict_product_risk_from_db(db, selected_stock, models, user_id=user['id'])
                            if res:
                                risk = res["product_risk"]
                                if risk.lower() == "low":
                                    st.success(f"Product Return Risk ({selected_stock}): **{risk}**")
                                elif risk.lower() == "medium":
                                    st.warning(f"Product Return Risk ({selected_stock}): **{risk}**")
                                else:
                                    st.error(f"Product Return Risk ({selected_stock}): **{risk}**")
                                st.json(res["features"])
            else:
                cancellation_rate = st.number_input("Cancellation Row Rate", value=0.05, step=0.01, format="%.3f")
                credit_ratio = st.number_input("Credit To Purchase Ratio", value=0.02, step=0.01, format="%.3f")
                avg_price = st.number_input("Average Unit Price (£)", value=15.5, step=1.0)
                prod_invoices = st.number_input("Product Total Invoices", value=12, step=1)
                prod_purchase = st.number_input("Product Total Purchase Amount (£)", value=3400.0, step=100.0)
                neg_qty = st.number_input("Negative Quantity Rows", value=1, step=1)

                if st.button("Predict Product Risk"):
                    if not has_local_models:
                        st.error("Models not available.")
                    else:
                        m1 = models["m1"]
                        payload = {
                            "CancellationRowRate": cancellation_rate,
                            "CreditToPurchaseRatio": credit_ratio,
                            "AvgUnitPrice": avg_price,
                            "TotalInvoices": prod_invoices,
                            "TotalPurchaseAmount": prod_purchase,
                            "NegativeQuantityRows": neg_qty,
                        }
                        features = pd.DataFrame([payload])
                        pred = m1["model"].predict(features[m1["features"]])
                        risk = str(m1["label_encoder"].inverse_transform(pred)[0])
                        with get_db_session() as db:
                            log_prediction(
                                db,
                                user_id=user['id'],
                                prediction_type="product_risk",
                                entity_id=None,
                                input_data=payload,
                                result_data={"product_risk": risk},
                            )

                        if risk.lower() == "low":
                            st.success(f"Product Return Risk: **{risk}**")
                        elif risk.lower() == "medium":
                            st.warning(f"Product Return Risk: **{risk}**")
                        else:
                            st.error(f"Product Return Risk: **{risk}**")

        with col_cust:
            st.subheader("👤 Customer Return Behaviour")
            cust_mode = st.radio(
                "Customer Data Source",
                ["Live from Database", "Manual Input"],
                horizontal=True,
                key="cust_mode",
            )
            if cust_mode == "Live from Database":
                with get_db_session() as db:
                    cust_df = get_customer_features_from_db(db)
                if cust_df.empty:
                    st.info("No customer transactions stored in DB yet.")
                else:
                    selected_cust = st.selectbox(
                        "Select Stored Customer ID",
                        options=cust_df["CustomerID"].tolist(),
                    )
                    if st.button("Predict Stored Customer Return"):
                        if not has_local_models:
                            st.error("Models not available.")
                        else:
                            with get_db_session() as db:
                                res = predict_customer_return_from_db(db, selected_cust, models, user_id=user['id'])
                            if res:
                                prob = res["high_risk_probability"]
                                st.metric("High-Risk Probability", f"{prob * 100:.1f}%")
                                st.progress(min(prob, 1.0))
                                if res["risk"] == "High":
                                    st.error("⚠️ High Risk Customer (Likely to Return)")
                                else:
                                    st.success("✅ Low Risk Customer")
                                st.json(res["features"])
            else:
                cust_invoices = st.number_input("Customer Total Invoices", value=10, step=1)
                cust_canc_inv = st.number_input("Customer Cancellation Invoices", value=1, step=1)
                cust_canc_rate = st.number_input("Customer Cancellation Rate", value=0.10, step=0.01, format="%.2f")
                cust_amount = st.number_input("Customer Total Purchase Amount (£)", value=1250.0, step=50.0)
                cust_avg_val = st.number_input("Average Purchase Value (£)", value=125.0, step=10.0)

                if st.button("Predict Customer Return"):
                    if not has_local_models:
                        st.error("Models not available.")
                    else:
                        m2 = models["m2"]
                        payload = {
                            "TotalInvoices": cust_invoices,
                            "CancellationInvoices": cust_canc_inv,
                            "CancellationRate": cust_canc_rate,
                            "TotalPurchaseAmount": cust_amount,
                            "AvgPurchaseValue": cust_avg_val,
                        }
                        features = pd.DataFrame([payload])
                        prob = float(m2["model"].predict_proba(features[m2["features"]])[0][1])
                        threshold = float(m2["threshold"])
                        is_high = prob > threshold
                        with get_db_session() as db:
                            log_prediction(
                                db,
                                user_id=user['id'],
                                prediction_type="customer_return",
                                entity_id=None,
                                input_data=payload,
                                result_data={"high_risk_probability": round(prob, 4), "risk": "High" if is_high else "Low"},
                            )

                        st.metric("High-Risk Probability", f"{prob * 100:.1f}%")
                        st.progress(min(prob, 1.0))
                        if is_high:
                            st.error("⚠️ High Risk Customer (Likely to Return)")
                        else:
                            st.success("✅ Low Risk Customer")

# ----------------- TAB 4: FORECASTS & LIVE DAILY TRENDS -----------------
with tabs[3]:
    st.subheader("Future Forecasts (Prophet) & Live Database Daily Trends")
    with get_db_session() as db:
        daily_df = get_daily_series_from_db(db)

    if not daily_df.empty:
        st.markdown("### 📊 Live Daily Activity from Database")
        fig_live = go.Figure()
        fig_live.add_trace(go.Bar(x=daily_df["Date"], y=daily_df["Revenue"], name="Daily Revenue (£)", marker_color="#2ca02c"))
        fig_live.update_layout(title="Stored Daily Revenue", xaxis_title="Date", yaxis_title="Revenue (£)")
        st.plotly_chart(fig_live, use_container_width=True)

    forecast_days = st.slider("Forecast Horizon (Days)", min_value=7, max_value=90, value=28, step=7)
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🛒 Sales Forecast")
        if st.button("Generate Sales Forecast", key="sales_btn"):
            if not has_local_models:
                st.error("Models not available.")
            else:
                with st.spinner("Forecasting sales..."):
                    m3 = models["m3"]
                    future = m3.make_future_dataframe(periods=forecast_days)
                    forecast = m3.predict(future)
                    df_sales = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(forecast_days).copy()

                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=df_sales["ds"], y=df_sales["yhat_upper"],
                        mode="lines", line=dict(width=0), showlegend=False,
                    ))
                    fig.add_trace(go.Scatter(
                        x=df_sales["ds"], y=df_sales["yhat_lower"],
                        mode="lines", line=dict(width=0), fill="tonexty",
                        fillcolor="rgba(0,100,255,0.15)", name="Confidence Interval",
                    ))
                    fig.add_trace(go.Scatter(
                        x=df_sales["ds"], y=df_sales["yhat"],
                        mode="lines+markers", line=dict(color="#1f77b4", width=2),
                        name="Predicted Sales",
                    ))
                    fig.update_layout(title=f"Predicted Sales ({forecast_days} Days)", xaxis_title="Date", yaxis_title="Sales Value")
                    st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("### ❌ Cancellation Forecast")
        if st.button("Generate Cancellation Forecast", key="canc_btn"):
            if not has_local_models:
                st.error("Models not available.")
            else:
                with st.spinner("Forecasting cancellations..."):
                    m4 = models["m4"]
                    future = m4.make_future_dataframe(periods=forecast_days)
                    forecast = m4.predict(future)
                    df_canc = forecast[["ds", "yhat"]].tail(forecast_days).copy()
                    df_canc["predicted_cancellations"] = np.clip(np.expm1(df_canc["yhat"]), 0, None).round(2)

                    fig = go.Figure()
                    fig.add_trace(go.Bar(
                        x=df_canc["ds"], y=df_canc["predicted_cancellations"],
                        marker_color="#ff7f0e", name="Cancellations",
                    ))
                    fig.update_layout(title=f"Predicted Cancellations ({forecast_days} Days)", xaxis_title="Date", yaxis_title="Units")
                    st.plotly_chart(fig, use_container_width=True)

# ----------------- TAB 5: ANOMALY DETECTION -----------------
with tabs[4]:
    st.subheader("🔍 Unusual Transaction Detection")
    st.markdown("### 🚨 Flagged Anomalies in Database")
    with get_db_session() as db:
        anom_total, anom_rows = query_transactions(db, is_anomaly=True, limit=50)
    if anom_rows:
        st.warning(f"Found {anom_total:,} anomalous transactions stored in database.")
        st.dataframe(pd.DataFrame([serialize_transaction(r) for r in anom_rows]), use_container_width=True)
    else:
        st.success("No anomalous transactions stored in database yet.")

    st.markdown("---")
    if can("predict"):
        st.markdown("### 🧪 Test Single Transaction Manually")
        col_a1, col_a2 = st.columns(2)
        with col_a1:
            qty = st.number_input("Transaction Quantity", value=12.0, step=1.0)
            unit_p = st.number_input("Unit Price (£)", value=25.0, step=5.0)
        with col_a2:
            tot_amt = st.number_input("Total Amount (£)", value=300.0, step=50.0)
            hour = st.slider("Hour of Day (0-23)", min_value=0, max_value=23, value=14)

        if st.button("Analyze Transaction"):
            if not has_local_models:
                st.error("Models not available.")
            else:
                m6 = models["m6"]
                payload = {"Quantity": qty, "UnitPrice": unit_p, "TotalAmount": tot_amt, "Hour": hour}
                features = pd.DataFrame([payload])
                scaled = m6["scaler"].transform(features[m6["features"]])
                pred = int(m6["model"].predict(scaled)[0])
                score = float(m6["model"].score_samples(scaled)[0])
                is_anomaly = pred == -1
                with get_db_session() as db:
                    log_prediction(
                        db,
                        user_id=user['id'],
                        prediction_type="anomaly",
                        entity_id=None,
                        input_data=payload,
                        result_data={"anomaly": is_anomaly, "anomaly_score": round(score, 4)},
                    )

                if is_anomaly:
                    st.error(f"🚨 **Unusual Transaction** (Anomaly Score: {score:.4f})")
                else:
                    st.success(f"✅ **Normal Transaction** (Anomaly Score: {score:.4f})")
    else:
        st.info("🔒 Manual anomaly testing requires the Sales Manager or Admin role.")
# ----------------- TAB 6: FINANCIAL IMPACT -----------------
with tabs[5]:
    if not can("predict"):
        st.info("🔒 Financial scenarios require the Sales Manager or Admin role.")
    else:
        st.subheader("💵 Financial Impact & Potential Savings")
        st.markdown("Calculate savings from live stored refund/credit volume or a custom target.")

        default_credit = live_summary["total_credit_volume"] if live_summary["total_credit_volume"] > 0 else 10000.0
        col_f1, col_f2 = st.columns(2)
        with col_f1:
            credit_input = st.number_input(
                "Total Credit/Refund Volume (£)",
                value=float(default_credit),
                step=500.0,
            )
            reduction_slider = st.slider("Target Return Reduction (%)", min_value=1, max_value=50, value=20)
            st.caption(f"Live DB Credit Volume: £{live_summary['total_credit_volume']:,.2f}")

        with col_f2:
            if st.button("Calculate Savings"):
                pct = reduction_slider / 100.0
                saving = credit_input * pct
                with get_db_session() as db:
                    log_prediction(
                        db,
                        user_id=user['id'],
                        prediction_type="financial_impact",
                        entity_id=None,
                        input_data={"total_credit": credit_input, "reduction_pct": pct},
                        result_data={"potential_saving": round(saving, 2)},
                    )
                st.metric(
                    label="Estimated Direct Cost Savings",
                    value=f"£{saving:,.2f}",
                    delta=f"{reduction_slider}% reduction",
                )

# ----------------- TAB 7: USER MANAGEMENT (admin only) -----------------
if can("manage_users"):
    with tabs[6]:
        st.subheader("👥 User Management")
        with get_db_session() as db:
            all_users = [
                {"id": u.id, "name": u.name, "email": u.email, "role": u.role, "active": u.is_active}
                for u in db.query(User).order_by(User.id).all()
            ]
        st.dataframe(pd.DataFrame(all_users), use_container_width=True)
        st.markdown("#### Change role / deactivate")
        u1, u2, u3 = st.columns(3)
        target_id = u1.selectbox("User", [u["id"] for u in all_users],
                                 format_func=lambda i: next(x["email"] for x in all_users if x["id"] == i))
        target = next(x for x in all_users if x["id"] == target_id)
        new_role = u2.selectbox("Role", list(ROLES), index=list(ROLES).index(target["role"]))
        new_active = u3.checkbox("Account active", value=target["active"])
        if st.button("Save user changes"):
            if target_id == user["id"] and (new_role != "admin" or not new_active):
                st.error("You cannot remove your own admin access.")
            else:
                with get_db_session() as db:
                    t = db.get(User, target_id)
                    t.role, t.is_active = new_role, new_active
                    db.commit()
                st.success("User updated.")
                st.rerun()
        st.markdown("#### Create a user with a specific role")
        with st.form("admin_create_user", clear_on_submit=True):
            n1, n2, n3, n4 = st.columns(4)
            nn, ne = n1.text_input("Name"), n2.text_input("Email")
            npw, nr = n3.text_input("Password", type="password"), n4.selectbox("Role ", list(ROLES), index=2)
            if st.form_submit_button("Create user"):
                try:
                    with get_db_session() as db:
                        create_user(db, name=nn, email=ne, password=npw, role=nr)
                    st.success("User created.")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))
