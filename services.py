"""Business logic: ingestion, CRUD, analytics, ML inference. No FastAPI/Streamlit code here."""
import io
import json
import logging
import math
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sqlalchemy import Integer, cast, desc, func
from sqlalchemy.orm import Session, contains_eager, joinedload

from database import (
    Country,
    Customer,
    Invoice,
    PredictionLog,
    Product,
    TransactionRecord,
    User,
    utc_now_naive,
)

logger = logging.getLogger("sales_api.services")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.getenv("MODEL_DIR", os.path.join(BASE_DIR, "models"))
MODEL_FILES = {
    "m1": "feature1_product_risk.pkl",
    "m2": "feature2_customer_return.pkl",
    "m3": "feature3_sales_forecast.pkl",
    "m4": "feature4_cancellation_forecast.pkl",
    "m6": "feature6_anomaly.pkl",
}

_MODEL_CACHE: Optional[Dict[str, Any]] = None


class ModelsUnavailableError(RuntimeError):
    """Raised when the trained model files cannot be loaded."""


# ============================================================ ML MODELS
def _find_model_file(filename: str) -> str:
    for folder in (MODEL_DIR, BASE_DIR):  # also accept pkl files next to the code
        path = os.path.join(folder, filename)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"{filename} not found in {MODEL_DIR} or {BASE_DIR}")


def load_ml_models() -> Dict[str, Any]:
    """Load and cache the 5 trained models."""
    global _MODEL_CACHE
    if _MODEL_CACHE is None:
        try:
            _MODEL_CACHE = {k: joblib.load(_find_model_file(f)) for k, f in MODEL_FILES.items()}
        except Exception as exc:
            logger.exception("Could not load ML models")
            raise ModelsUnavailableError(f"ML models could not be loaded: {exc}") from exc
    return _MODEL_CACHE


def set_models_for_testing(models: Optional[Dict[str, Any]]) -> None:
    global _MODEL_CACHE
    _MODEL_CACHE = models


def predict_product_risk_manual(models: Dict[str, Any], data: Dict[str, Any]) -> Dict[str, Any]:
    m1 = models["m1"]
    features = pd.DataFrame([data])
    pred = m1["model"].predict(features[m1["features"]])
    return {"product_risk": str(m1["label_encoder"].inverse_transform(pred)[0])}


def predict_customer_return_manual(models: Dict[str, Any], data: Dict[str, Any]) -> Dict[str, Any]:
    m2 = models["m2"]
    features = pd.DataFrame([data])
    prob = float(m2["model"].predict_proba(features[m2["features"]])[0][1])
    high = prob > float(m2["threshold"])
    return {"high_risk_probability": round(prob, 4), "prediction": int(high), "risk": "High" if high else "Low"}


def predict_anomaly_manual(models: Dict[str, Any], data: Dict[str, Any]) -> Dict[str, Any]:
    m6 = models["m6"]
    scaled = m6["scaler"].transform(pd.DataFrame([data])[m6["features"]])
    pred = int(m6["model"].predict(scaled)[0])
    score = float(m6["model"].score_samples(scaled)[0])
    return {
        "anomaly": pred == -1,
        "result": "Unusual Transaction" if pred == -1 else "Normal Transaction",
        "anomaly_score": round(score, 4),
    }


def forecast_sales(models: Dict[str, Any], days: int) -> pd.DataFrame:
    _check_days(days)
    m3 = models["m3"]
    fc = m3.predict(m3.make_future_dataframe(periods=days))
    return fc[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(days).copy()


def forecast_cancellations(models: Dict[str, Any], days: int) -> pd.DataFrame:
    _check_days(days)
    m4 = models["m4"]
    fc = m4.predict(m4.make_future_dataframe(periods=days))
    out = fc[["ds", "yhat"]].tail(days).copy()
    out["predicted_cancellations"] = np.clip(np.expm1(out["yhat"]), 0, None).round(2)
    return out[["ds", "predicted_cancellations"]]


def _check_days(days: int) -> None:
    if not 1 <= int(days) <= 365:
        raise ValueError("days must be between 1 and 365")


def compute_financial_impact(total_credit: float, reduction_pct: float) -> Dict[str, Any]:
    if total_credit < 0 or not 0 <= reduction_pct <= 1:
        raise ValueError("total_credit must be >= 0 and reduction_pct must be between 0 and 1")
    return {
        "total_credit": total_credit,
        "reduction_percentage": round(reduction_pct * 100, 2),
        "potential_saving": round(total_credit * reduction_pct, 2),
    }


# ======================================================== VALIDATION / DERIVED
def normalize_timestamp(dt: Optional[datetime]) -> datetime:
    """Optional aware/naive datetime -> naive UTC datetime (defaults to now)."""
    if dt is None:
        return utc_now_naive()
    if dt.tzinfo is not None:
        return dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def clean_item(item: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and normalise one raw transaction dict. Raises ValueError on bad input."""
    invoice_no = str(item.get("invoice_no") or "").strip()
    stock_code = str(item.get("stock_code") or "").strip()
    if not invoice_no:
        raise ValueError("invoice_no is required")
    if not stock_code:
        raise ValueError("stock_code is required")
    try:
        qty = float(item.get("quantity"))
        price = float(item.get("unit_price"))
    except (TypeError, ValueError):
        raise ValueError("quantity and unit_price must be numbers")
    if not (math.isfinite(qty) and math.isfinite(price)):
        raise ValueError("quantity and unit_price must be finite numbers")
    if qty == 0:
        raise ValueError("quantity cannot be 0")
    if price < 0:
        raise ValueError("unit_price cannot be negative")
    if abs(qty) > 1_000_000 or price > 1_000_000:
        raise ValueError("quantity or unit_price is out of the allowed range")

    desc = str(item.get("description") or "").strip()
    country = str(item.get("country") or "").strip()
    cust = item.get("customer_id")
    cust = str(cust).strip() if cust is not None and str(cust).strip() not in ("", "nan", "None") else None
    return {
        "invoice_no": invoice_no,
        "stock_code": stock_code,
        "description": desc if desc and desc.lower() != "nan" else "Unknown",
        "quantity": qty,
        "unit_price": price,
        "invoice_date": normalize_timestamp(item.get("invoice_date")),
        "customer_id": cust,
        "country": country if country and country.lower() != "nan" else "Unknown",
    }


def compute_derived(quantity: float, unit_price: float, hour: int) -> Dict[str, Any]:
    """Derived analytics columns (kept identical to the training pipeline)."""
    total = round(quantity * unit_price, 4)
    return {
        "is_negative_quantity": quantity < 0,
        "total_amount": total,
        "purchase_amount": total if (quantity > 0 and unit_price > 0) else 0.0,
        "credit_amount": round(abs(total), 4) if quantity < 0 else 0.0,
        "hour": int(hour),
    }


def split_valid_items(items: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Clean every row; return (valid_rows, error_messages). Never raises."""
    valid, errors = [], []
    for idx, item in enumerate(items, start=1):
        try:
            valid.append(clean_item(item))
        except ValueError as exc:
            errors.append(f"row {idx}: {exc}")
    return valid, errors


def score_anomaly_batch(df_features: pd.DataFrame, m6: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    scaled = m6["scaler"].transform(df_features[m6["features"]])
    preds = m6["model"].predict(scaled)
    scores = m6["model"].score_samples(scaled)
    return preds == -1, np.round(scores, 4)


# ================================================================ INGESTION
def _ensure_reference_rows(db: Session, rows: List[Dict[str, Any]]) -> None:
    """Create missing country/customer/product/invoice rows for a batch (flushes, no commit)."""
    countries = {r["country"] for r in rows}
    existing_c = {c.name: c for c in db.query(Country).filter(Country.name.in_(countries)).all()}
    for name in countries - existing_c.keys():
        c = Country(name=name)
        db.add(c)
        existing_c[name] = c
    db.flush()  # assigns country ids

    cust_ids = {r["customer_id"] for r in rows if r["customer_id"]}
    have = {c.customer_id for c in db.query(Customer.customer_id).filter(Customer.customer_id.in_(cust_ids)).all()} if cust_ids else set()
    db.add_all([Customer(customer_id=cid) for cid in cust_ids - have])

    prods: Dict[str, str] = {}
    for r in rows:
        if r["stock_code"] not in prods or prods[r["stock_code"]] == "Unknown":
            prods[r["stock_code"]] = r["description"]
    existing_p = {p.stock_code: p for p in db.query(Product).filter(Product.stock_code.in_(prods)).all()}
    for code, desc in prods.items():
        if code in existing_p:
            if existing_p[code].description == "Unknown" and desc != "Unknown":
                existing_p[code].description = desc
        else:
            db.add(Product(stock_code=code, description=desc))

    inv_first: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        inv_first.setdefault(r["invoice_no"], r)
    have_inv = {i.invoice_no for i in db.query(Invoice.invoice_no).filter(Invoice.invoice_no.in_(inv_first)).all()}
    for inv_no, r in inv_first.items():
        if inv_no not in have_inv:
            db.add(Invoice(
                invoice_no=inv_no,
                customer_id=r["customer_id"],
                country_id=existing_c[r["country"]].id,
                invoice_date=r["invoice_date"],
                is_cancelled=inv_no.upper().startswith("C"),
            ))
    db.flush()


def ingest_transactions_batch(
    db: Session,
    items: List[Dict[str, Any]],
    models: Optional[Dict[str, Any]] = None,
    user_id: Optional[int] = None,
) -> List[TransactionRecord]:
    """Validate, normalise and store a batch atomically. Raises ValueError if any row is invalid."""
    if not items:
        return []
    rows, errors = split_valid_items(items)
    if errors:
        raise ValueError("; ".join(errors[:5]) + (f" (+{len(errors) - 5} more)" if len(errors) > 5 else ""))
    return _store_rows(db, rows, models, user_id)


def ingest_valid_rows(
    db: Session,
    rows: List[Dict[str, Any]],
    models: Optional[Dict[str, Any]] = None,
    user_id: Optional[int] = None,
) -> List[TransactionRecord]:
    """Store rows that already passed ``split_valid_items`` (used by CSV upload)."""
    return _store_rows(db, rows, models, user_id) if rows else []


def _store_rows(db, rows, models, user_id) -> List[TransactionRecord]:
    try:
        _ensure_reference_rows(db, rows)
        records = []
        for r in rows:
            d = compute_derived(r["quantity"], r["unit_price"], r["invoice_date"].hour)
            records.append(TransactionRecord(
                invoice_no=r["invoice_no"],
                stock_code=r["stock_code"],
                quantity=r["quantity"],
                unit_price=r["unit_price"],
                is_return_like=d["is_negative_quantity"] and not r["invoice_no"].upper().startswith("C"),
                created_by=user_id,
                **d,
            ))
        if models and "m6" in models:
            feats = pd.DataFrame([
                {"Quantity": t.quantity, "UnitPrice": t.unit_price, "TotalAmount": t.total_amount, "Hour": t.hour}
                for t in records
            ])
            flags, scores = score_anomaly_batch(feats, models["m6"])
            for t, flag, score in zip(records, flags, scores):
                t.is_anomaly, t.anomaly_score = bool(flag), float(score)
        db.add_all(records)
        db.commit()
    except Exception:
        db.rollback()
        raise
    ids = [t.id for t in records]
    return _fetch_with_relations(db, ids)


def ingest_transaction(
    db: Session,
    *,
    invoice_no: str,
    stock_code: str,
    quantity: float,
    unit_price: float,
    description: Optional[str] = None,
    invoice_date: Optional[datetime] = None,
    customer_id: Optional[str] = None,
    country: Optional[str] = None,
    models: Optional[Dict[str, Any]] = None,
    user_id: Optional[int] = None,
) -> TransactionRecord:
    item = {
        "invoice_no": invoice_no, "stock_code": stock_code, "quantity": quantity,
        "unit_price": unit_price, "description": description, "invoice_date": invoice_date,
        "customer_id": customer_id, "country": country,
    }
    return ingest_transactions_batch(db, [item], models=models, user_id=user_id)[0]


def parse_transactions_csv_bytes(raw: bytes) -> List[Dict[str, Any]]:
    """Parse raw CSV bytes into raw transaction dicts (validation happens later per row)."""
    df = pd.read_csv(io.BytesIO(raw))
    col_map = {c.strip().lower(): c for c in df.columns}
    missing = [r for r in ("invoiceno", "stockcode", "quantity", "unitprice") if r not in col_map]
    if missing:
        raise ValueError(
            f"CSV missing required columns: {missing}. Expected InvoiceNo, StockCode, Quantity, UnitPrice."
        )

    def cell(row, key):
        return row[col_map[key]] if key in col_map and pd.notna(row[col_map[key]]) else None

    items: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        inv_date = cell(row, "invoicedate")
        cust = cell(row, "customerid")
        if isinstance(cust, (int, float)) and float(cust).is_integer():
            cust = str(int(cust))
        items.append({
            "invoice_no": cell(row, "invoiceno"),
            "stock_code": cell(row, "stockcode"),
            "quantity": cell(row, "quantity"),
            "unit_price": cell(row, "unitprice"),
            "description": cell(row, "description"),
            "invoice_date": pd.to_datetime(inv_date).to_pydatetime() if inv_date is not None else None,
            "customer_id": cust,
            "country": cell(row, "country"),
        })
    return items


# ====================================================== READ / UPDATE / DELETE
def _fetch_with_relations(db: Session, ids: List[int]) -> List[TransactionRecord]:
    if not ids:
        return []
    rows = (
        db.query(TransactionRecord)
        .options(
            joinedload(TransactionRecord.product),
            joinedload(TransactionRecord.invoice).joinedload(Invoice.country),
        )
        .filter(TransactionRecord.id.in_(ids))
        .all()
    )
    order = {i: n for n, i in enumerate(ids)}
    return sorted(rows, key=lambda r: order[r.id])


def get_transaction(db: Session, transaction_id: int) -> Optional[TransactionRecord]:
    found = _fetch_with_relations(db, [transaction_id])
    return found[0] if found else None


def update_transaction(
    db: Session,
    record: TransactionRecord,
    *,
    quantity: Optional[float] = None,
    unit_price: Optional[float] = None,
    models: Optional[Dict[str, Any]] = None,
) -> TransactionRecord:
    """UPDATE: change quantity/price, recompute derived columns and re-score anomaly."""
    qty = record.quantity if quantity is None else quantity
    price = record.unit_price if unit_price is None else unit_price
    clean = clean_item({
        "invoice_no": record.invoice_no, "stock_code": record.stock_code,
        "quantity": qty, "unit_price": price,
    })
    d = compute_derived(clean["quantity"], clean["unit_price"], record.hour)
    record.quantity, record.unit_price = clean["quantity"], clean["unit_price"]
    for key, value in d.items():
        setattr(record, key, value)
    if models and "m6" in models:
        flags, scores = score_anomaly_batch(
            pd.DataFrame([{"Quantity": record.quantity, "UnitPrice": record.unit_price,
                           "TotalAmount": record.total_amount, "Hour": record.hour}]),
            models["m6"],
        )
        record.is_anomaly, record.anomaly_score = bool(flags[0]), float(scores[0])
    record.updated_at = utc_now_naive()
    db.commit()
    return get_transaction(db, record.id)


def delete_transaction(db: Session, record: TransactionRecord) -> None:
    """DELETE a line item; remove the invoice too when it has no items left."""
    invoice_no = record.invoice_no
    db.delete(record)
    db.flush()
    if db.query(func.count(TransactionRecord.id)).filter(TransactionRecord.invoice_no == invoice_no).scalar() == 0:
        inv = db.get(Invoice, invoice_no)
        if inv is not None:
            db.delete(inv)
    db.commit()


def serialize_transaction(r: TransactionRecord) -> Dict[str, Any]:
    inv = r.invoice
    return {
        "id": r.id,
        "invoice_no": r.invoice_no,
        "stock_code": r.stock_code,
        "description": r.product.description if r.product else None,
        "quantity": r.quantity,
        "invoice_date": inv.invoice_date.isoformat() if inv and inv.invoice_date else None,
        "unit_price": r.unit_price,
        "customer_id": inv.customer_id if inv else None,
        "country": inv.country.name if inv and inv.country else None,
        "is_cancelled": inv.is_cancelled if inv else False,
        "is_negative_quantity": r.is_negative_quantity,
        "is_return_like": r.is_return_like,
        "total_amount": r.total_amount,
        "purchase_amount": r.purchase_amount,
        "credit_amount": r.credit_amount,
        "hour": r.hour,
        "is_anomaly": r.is_anomaly,
        "anomaly_score": r.anomaly_score,
        "created_by": r.created_by,
        "created_at": r.created_at.isoformat() if r.created_at else None,
        "updated_at": r.updated_at.isoformat() if r.updated_at else None,
    }


def query_transactions(
    db: Session,
    *,
    stock_code: Optional[str] = None,
    customer_id: Optional[str] = None,
    invoice_no: Optional[str] = None,
    country: Optional[str] = None,
    is_cancelled: Optional[bool] = None,
    is_anomaly: Optional[bool] = None,
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
    limit: int = 100,
    offset: int = 0,
) -> Tuple[int, List[TransactionRecord]]:
    q = (
        db.query(TransactionRecord)
        .join(TransactionRecord.invoice)
        .join(Invoice.country)
        .options(
            contains_eager(TransactionRecord.invoice).contains_eager(Invoice.country),
            joinedload(TransactionRecord.product),
        )
    )
    if stock_code:
        q = q.filter(TransactionRecord.stock_code == stock_code.strip())
    if customer_id:
        q = q.filter(Invoice.customer_id == customer_id.strip())
    if invoice_no:
        q = q.filter(TransactionRecord.invoice_no == invoice_no.strip())
    if country:
        q = q.filter(Country.name == country.strip())
    if is_cancelled is not None:
        q = q.filter(Invoice.is_cancelled == is_cancelled)
    if is_anomaly is not None:
        q = q.filter(TransactionRecord.is_anomaly == is_anomaly)
    if start_date is not None:
        q = q.filter(Invoice.invoice_date >= normalize_timestamp(start_date))
    if end_date is not None:
        q = q.filter(Invoice.invoice_date <= normalize_timestamp(end_date))

    total = q.count()
    rows = q.order_by(desc(Invoice.invoice_date), desc(TransactionRecord.id)).offset(offset).limit(limit).all()
    return total, rows


# ================================================================ ANALYTICS
def get_analytics_summary(db: Session) -> Dict[str, Any]:
    empty = {
        "total_transactions": 0, "total_purchase_revenue": 0.0, "total_credit_volume": 0.0,
        "net_revenue": 0.0, "cancelled_transactions": 0, "cancellation_rate": 0.0,
        "anomalous_transactions": 0, "unique_products": 0, "unique_customers": 0,
        "earliest_date": None, "latest_date": None,
    }
    T = TransactionRecord
    agg = (
        db.query(
            func.count(T.id),
            func.coalesce(func.sum(T.purchase_amount), 0.0),
            func.coalesce(func.sum(T.credit_amount), 0.0),
            func.coalesce(func.sum(T.total_amount), 0.0),
            func.count(func.distinct(T.stock_code)),
            func.count(func.distinct(Invoice.customer_id)),
            func.min(Invoice.invoice_date),
            func.max(Invoice.invoice_date),
            func.coalesce(func.sum(cast(Invoice.is_cancelled, Integer)), 0),
            func.coalesce(func.sum(cast(T.is_anomaly, Integer)), 0),
        )
        .select_from(T)
        .join(Invoice, T.invoice_no == Invoice.invoice_no)
        .one()
    )
    total = int(agg[0])
    if total == 0:
        return empty
    cancelled = int(agg[8])
    return {
        "total_transactions": total,
        "total_purchase_revenue": round(float(agg[1]), 2),
        "total_credit_volume": round(float(agg[2]), 2),
        "net_revenue": round(float(agg[3]), 2),
        "cancelled_transactions": cancelled,
        "cancellation_rate": round(cancelled / total, 4),
        "anomalous_transactions": int(agg[9]),
        "unique_products": int(agg[4]),
        "unique_customers": int(agg[5]),
        "earliest_date": agg[6].isoformat() if agg[6] else None,
        "latest_date": agg[7].isoformat() if agg[7] else None,
    }


def _load_transactions_df(
    db: Session, *, stock_code: Optional[str] = None, customer_id: Optional[str] = None
) -> pd.DataFrame:
    T = TransactionRecord
    q = (
        db.query(
            T.invoice_no, T.stock_code, Product.description, T.quantity, Invoice.invoice_date,
            T.unit_price, Invoice.customer_id, Country.name, Invoice.is_cancelled,
            T.is_negative_quantity, T.total_amount, T.purchase_amount, T.credit_amount,
        )
        .select_from(T)
        .join(Invoice, T.invoice_no == Invoice.invoice_no)
        .join(Product, T.stock_code == Product.stock_code)
        .join(Country, Invoice.country_id == Country.id)
    )
    if stock_code:
        q = q.filter(T.stock_code == stock_code.strip())
    if customer_id:
        q = q.filter(Invoice.customer_id == customer_id.strip())
    rows = q.all()
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows, columns=[
        "InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate", "UnitPrice",
        "CustomerID", "Country", "IsCancelled", "IsNegativeQuantity", "TotalAmount",
        "PurchaseAmount", "CreditAmount",
    ])


def get_product_features_from_db(db: Session, stock_code: Optional[str] = None) -> pd.DataFrame:
    """Product-level features matching the Feature-1 training pipeline."""
    df = _load_transactions_df(db, stock_code=stock_code)
    if df.empty:
        return pd.DataFrame()
    g = df.groupby("StockCode").agg(
        Description=("Description", "first"),
        TotalInvoices=("InvoiceNo", "nunique"),
        TotalRows=("InvoiceNo", "size"),
        TotalPurchaseAmount=("TotalAmount", "sum"),
        AvgUnitPrice=("UnitPrice", "mean"),
        NegativeQuantityRows=("IsNegativeQuantity", "sum"),
        CancelRows=("IsCancelled", "sum"),
    ).reset_index()
    g["CancellationRowRate"] = g["CancelRows"] / g["TotalRows"].clip(lower=1)
    cancel_totals = (
        df[df["IsCancelled"]].groupby("StockCode")["TotalAmount"].sum()
        .reindex(g["StockCode"]).fillna(0).abs().values
    )
    g["CreditToPurchaseRatio"] = cancel_totals / g["TotalPurchaseAmount"].abs().clip(lower=1)
    return g


def predict_product_risk_from_db(
    db: Session, stock_code: str, models: Dict[str, Any], user_id: Optional[int] = None
) -> Optional[Dict[str, Any]]:
    prod_df = get_product_features_from_db(db, stock_code=stock_code)
    if prod_df.empty:
        return None
    m1 = models["m1"]
    row = prod_df.iloc[0]
    X = prod_df[m1["features"]].replace([np.inf, -np.inf], np.nan).fillna(0)
    risk = str(m1["label_encoder"].inverse_transform(m1["model"].predict(X))[0])
    features_dict = {
        "CancellationRowRate": round(float(row["CancellationRowRate"]), 4),
        "CreditToPurchaseRatio": round(float(row["CreditToPurchaseRatio"]), 4),
        "AvgUnitPrice": round(float(row["AvgUnitPrice"]), 4),
        "TotalInvoices": int(row["TotalInvoices"]),
        "TotalPurchaseAmount": round(float(row["TotalPurchaseAmount"]), 2),
        "NegativeQuantityRows": int(row["NegativeQuantityRows"]),
    }
    result = {
        "stock_code": str(row["StockCode"]),
        "description": str(row["Description"]),
        "total_rows": int(row["TotalRows"]),
        "features": features_dict,
        "product_risk": risk,
    }
    log_prediction(db, prediction_type="product_risk", entity_id=result["stock_code"],
                   input_data=features_dict, result_data={"product_risk": risk}, user_id=user_id)
    return result


def get_customer_features_from_db(db: Session, customer_id: Optional[str] = None) -> pd.DataFrame:
    """Customer-level features matching the Feature-2 training pipeline."""
    df = _load_transactions_df(db, customer_id=customer_id)
    if df.empty:
        return pd.DataFrame()
    df = df.dropna(subset=["CustomerID"]).copy()
    if df.empty:
        return pd.DataFrame()
    g = df.groupby("CustomerID").agg(
        TotalInvoices=("InvoiceNo", "nunique"),
        PurchaseInvoices=("InvoiceNo", lambda s: s[~df.loc[s.index, "IsCancelled"]].nunique()),
        CancellationInvoices=("InvoiceNo", lambda s: s[df.loc[s.index, "IsCancelled"]].nunique()),
        TotalPurchaseAmount=("TotalAmount", "sum"),
        AvgPurchaseValue=("TotalAmount", "mean"),
    ).reset_index()
    g["CancellationRate"] = g["CancellationInvoices"] / g["TotalInvoices"].clip(lower=1)
    return g


def predict_customer_return_from_db(
    db: Session, customer_id: str, models: Dict[str, Any], user_id: Optional[int] = None
) -> Optional[Dict[str, Any]]:
    cust_df = get_customer_features_from_db(db, customer_id=customer_id)
    if cust_df.empty:
        return None
    m2 = models["m2"]
    row = cust_df.iloc[0]
    X = cust_df[m2["features"]].replace([np.inf, -np.inf], np.nan).fillna(0)
    prob = float(m2["model"].predict_proba(X)[0][1])
    is_high = prob > float(m2["threshold"])
    features_dict = {
        "TotalInvoices": int(row["TotalInvoices"]),
        "CancellationInvoices": int(row["CancellationInvoices"]),
        "CancellationRate": round(float(row["CancellationRate"]), 4),
        "TotalPurchaseAmount": round(float(row["TotalPurchaseAmount"]), 2),
        "AvgPurchaseValue": round(float(row["AvgPurchaseValue"]), 2),
    }
    result = {
        "customer_id": str(row["CustomerID"]),
        "features": features_dict,
        "high_risk_probability": round(prob, 4),
        "prediction": int(is_high),
        "risk": "High" if is_high else "Low",
    }
    log_prediction(db, prediction_type="customer_return", entity_id=result["customer_id"],
                   input_data=features_dict,
                   result_data={"high_risk_probability": result["high_risk_probability"], "risk": result["risk"]},
                   user_id=user_id)
    return result


def get_daily_series_from_db(db: Session) -> pd.DataFrame:
    df = _load_transactions_df(db)
    if df.empty:
        return pd.DataFrame()
    df["Date"] = pd.to_datetime(df["InvoiceDate"]).dt.date
    daily_rev = df[df["Quantity"] > 0].groupby("Date")["TotalAmount"].sum().rename("Revenue")
    daily_canc = df[df["IsCancelled"]].groupby("Date").size().rename("Cancellations")
    daily_tx = df.groupby("Date").size().rename("Transactions")
    combined = pd.concat([daily_rev, daily_canc, daily_tx], axis=1).fillna(0).reset_index()
    return combined.sort_values("Date")


# ============================================================ PREDICTION LOG
def log_prediction(
    db: Session,
    *,
    prediction_type: str,
    entity_id: Optional[str],
    input_data: Dict[str, Any],
    result_data: Dict[str, Any],
    user_id: Optional[int] = None,
) -> PredictionLog:
    entry = PredictionLog(
        user_id=user_id,
        prediction_type=prediction_type,
        entity_id=entity_id,
        input_payload=json.dumps(input_data, default=str),
        result_payload=json.dumps(result_data, default=str),
    )
    db.add(entry)
    db.commit()
    db.refresh(entry)
    return entry


def query_predictions(
    db: Session,
    *,
    prediction_type: Optional[str] = None,
    entity_id: Optional[str] = None,
    user_id: Optional[int] = None,
    limit: int = 100,
    offset: int = 0,
) -> Tuple[int, List[Dict[str, Any]]]:
    q = db.query(PredictionLog, User.email).outerjoin(User, PredictionLog.user_id == User.id)
    if prediction_type:
        q = q.filter(PredictionLog.prediction_type == prediction_type.strip())
    if entity_id:
        q = q.filter(PredictionLog.entity_id == entity_id.strip())
    if user_id is not None:
        q = q.filter(PredictionLog.user_id == user_id)
    total = q.count()
    rows = q.order_by(desc(PredictionLog.created_at), desc(PredictionLog.id)).offset(offset).limit(limit).all()
    items = [
        {
            "id": r.id,
            "user": email,
            "prediction_type": r.prediction_type,
            "entity_id": r.entity_id,
            "input_payload": json.loads(r.input_payload),
            "result_payload": json.loads(r.result_payload),
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r, email in rows
    ]
    return total, items
