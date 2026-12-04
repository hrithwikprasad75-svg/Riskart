"""FastAPI application: authentication, RBAC-protected CRUD, analytics and ML endpoints."""
import logging
from contextlib import asynccontextmanager
from datetime import datetime
from typing import List, Optional

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator
from sqlalchemy.orm import Session

from database import ROLES, User, get_db, init_db
from security import (
    EMAIL_RE,
    authenticate_user,
    create_access_token,
    create_user,
    get_current_user,
    has_permission,
    require_permission,
)
from services import (
    ModelsUnavailableError,
    compute_financial_impact,
    delete_transaction,
    forecast_cancellations,
    forecast_sales,
    get_analytics_summary,
    get_customer_features_from_db,
    get_daily_series_from_db,
    get_product_features_from_db,
    get_transaction,
    ingest_transaction,
    ingest_transactions_batch,
    ingest_valid_rows,
    load_ml_models,
    log_prediction,
    parse_transactions_csv_bytes,
    predict_anomaly_manual,
    predict_customer_return_from_db,
    predict_customer_return_manual,
    predict_product_risk_from_db,
    predict_product_risk_manual,
    query_predictions,
    query_transactions,
    serialize_transaction,
    split_valid_items,
    update_transaction,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("sales_api")

MAX_CSV_BYTES = 10 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    try:
        load_ml_models()
    except ModelsUnavailableError as exc:  # API still starts; ML endpoints return 503
        logger.error("%s", exc)
    yield


app = FastAPI(
    title="Sales Manager Dashboard API",
    description=(
        "Secure retail sales API: JWT authentication, role-based access "
        "(admin / manager / analyst), normalized SQL storage, analytics and ML predictions."
    ),
    version="2.0.0",
    lifespan=lifespan,
)


# -------------------- ERROR HANDLING --------------------
@app.exception_handler(ModelsUnavailableError)
async def models_unavailable_handler(_: Request, exc: ModelsUnavailableError):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.exception_handler(ValueError)
async def value_error_handler(_: Request, exc: ValueError):
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(Exception)
async def unhandled_handler(_: Request, exc: Exception):
    logger.exception("Unhandled error")
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


# -------------------- SCHEMAS --------------------
class RegisterInput(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    email: str = Field(..., max_length=255)
    password: str = Field(..., min_length=8, max_length=128)

    @field_validator("email")
    @classmethod
    def _email(cls, v: str) -> str:
        if not EMAIL_RE.match(v.strip()):
            raise ValueError("invalid email address")
        return v.strip().lower()


class UserUpdate(BaseModel):
    role: Optional[str] = None
    is_active: Optional[bool] = None


class ProductInput(BaseModel):
    CancellationRowRate: float = Field(..., ge=0, le=1)
    CreditToPurchaseRatio: float = Field(..., ge=0)
    AvgUnitPrice: float = Field(..., ge=0)
    TotalInvoices: int = Field(..., ge=0)
    TotalPurchaseAmount: float
    NegativeQuantityRows: int = Field(..., ge=0)


class CustomerInput(BaseModel):
    TotalInvoices: int = Field(..., ge=0)
    CancellationInvoices: int = Field(..., ge=0)
    CancellationRate: float = Field(..., ge=0, le=1)
    TotalPurchaseAmount: float
    AvgPurchaseValue: float


class TransactionInput(BaseModel):
    Quantity: float
    UnitPrice: float = Field(..., ge=0)
    TotalAmount: float
    Hour: int = Field(..., ge=0, le=23)


class FinancialInput(BaseModel):
    total_credit: float = Field(..., ge=0)
    reduction_pct: float = Field(..., ge=0, le=1)


class TransactionCreate(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    invoice_no: str = Field(..., min_length=1, max_length=64, validation_alias=AliasChoices("invoice_no", "InvoiceNo"))
    stock_code: str = Field(..., min_length=1, max_length=64, validation_alias=AliasChoices("stock_code", "StockCode"))
    description: Optional[str] = Field(default="Unknown", max_length=255, validation_alias=AliasChoices("description", "Description"))
    quantity: float = Field(..., validation_alias=AliasChoices("quantity", "Quantity"))
    invoice_date: Optional[datetime] = Field(default=None, validation_alias=AliasChoices("invoice_date", "InvoiceDate"))
    unit_price: float = Field(..., ge=0, validation_alias=AliasChoices("unit_price", "UnitPrice"))
    customer_id: Optional[str] = Field(default=None, validation_alias=AliasChoices("customer_id", "CustomerID"))
    country: Optional[str] = Field(default="Unknown", max_length=128, validation_alias=AliasChoices("country", "Country"))

    @field_validator("quantity")
    @classmethod
    def _qty_nonzero(cls, v: float) -> float:
        if v == 0:
            raise ValueError("quantity cannot be 0")
        return v


class TransactionBatchCreate(BaseModel):
    transactions: List[TransactionCreate] = Field(..., min_length=1, max_length=5000)


class TransactionUpdate(BaseModel):
    quantity: Optional[float] = None
    unit_price: Optional[float] = Field(default=None, ge=0)


# -------------------- CORE / HEALTH (public) --------------------
@app.get("/", tags=["core"])
def home(db: Session = Depends(get_db)):
    try:
        models_loaded = len(load_ml_models())
    except ModelsUnavailableError:
        models_loaded = 0
    return {
        "message": "Sales Manager Dashboard API is running",
        "models": models_loaded,
        "stored_transactions": get_analytics_summary(db)["total_transactions"],
    }


@app.get("/health", tags=["core"])
def health(db: Session = Depends(get_db)):
    summary = get_analytics_summary(db)
    return {"status": "healthy", "database": "connected", "stored_transactions": summary["total_transactions"]}


# -------------------- AUTHENTICATION --------------------
def _public_user(u: User) -> dict:
    return {"id": u.id, "name": u.name, "email": u.email, "role": u.role, "is_active": u.is_active}


@app.post("/auth/register", status_code=201, tags=["auth"])
def register(payload: RegisterInput, db: Session = Depends(get_db)):
    """Self-registration. New accounts are *analyst*; the very first account becomes *admin*."""
    try:
        user = create_user(db, name=payload.name, email=payload.email, password=payload.password)
    except ValueError as exc:
        status = 409 if "already exists" in str(exc) else 400
        raise HTTPException(status_code=status, detail=str(exc))
    return _public_user(user)


@app.post("/auth/login", tags=["auth"])
def login(form: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    """OAuth2 password flow (username = email). Returns a bearer JWT."""
    user = authenticate_user(db, form.username, form.password)
    if user is None:
        raise HTTPException(status_code=401, detail="Incorrect email or password", headers={"WWW-Authenticate": "Bearer"})
    return {"access_token": create_access_token(user), "token_type": "bearer", "user": _public_user(user)}


@app.get("/auth/me", tags=["auth"])
def me(user: User = Depends(get_current_user)):
    return _public_user(user)


# -------------------- USER ADMINISTRATION (admin) --------------------
@app.get("/users", tags=["admin"])
def list_users(admin: User = Depends(require_permission("manage_users")), db: Session = Depends(get_db)):
    return [_public_user(u) for u in db.query(User).order_by(User.id).all()]


@app.patch("/users/{user_id}", tags=["admin"])
def update_user(
    user_id: int,
    payload: UserUpdate,
    admin: User = Depends(require_permission("manage_users")),
    db: Session = Depends(get_db),
):
    target = db.get(User, user_id)
    if target is None:
        raise HTTPException(status_code=404, detail="User not found")
    if payload.role is not None:
        if payload.role not in ROLES:
            raise HTTPException(status_code=400, detail=f"Role must be one of {ROLES}")
        target.role = payload.role
    if payload.is_active is not None:
        target.is_active = payload.is_active
    if target.id == admin.id and (target.role != "admin" or not target.is_active):
        db.rollback()
        raise HTTPException(status_code=400, detail="You cannot remove your own admin access.")
    db.commit()
    return _public_user(target)


# -------------------- TRANSACTIONS: CREATE / READ / UPDATE / DELETE --------------------
@app.post("/transactions", status_code=201, tags=["transactions"])
def create_transaction(payload: TransactionCreate, user: User = Depends(require_permission("write")), db: Session = Depends(get_db)):
    """CREATE: ingest one transaction, run anomaly detection, store it."""
    record = ingest_transaction(
        db,
        invoice_no=payload.invoice_no, stock_code=payload.stock_code, quantity=payload.quantity,
        unit_price=payload.unit_price, description=payload.description, invoice_date=payload.invoice_date,
        customer_id=payload.customer_id, country=payload.country,
        models=_models_or_none(), user_id=user.id,
    )
    return {"status": "stored", "transaction": serialize_transaction(record)}


@app.post("/transactions/batch", status_code=201, tags=["transactions"])
def create_transactions_batch(payload: TransactionBatchCreate, user: User = Depends(require_permission("write")), db: Session = Depends(get_db)):
    records = ingest_transactions_batch(db, [t.model_dump() for t in payload.transactions], models=_models_or_none(), user_id=user.id)
    return {
        "status": "stored",
        "inserted_count": len(records),
        "anomalies_detected": sum(1 for r in records if r.is_anomaly),
        "transactions": [serialize_transaction(r) for r in records],
    }


@app.post("/transactions/upload-csv", status_code=201, tags=["transactions"])
async def upload_transactions_csv(request: Request, user: User = Depends(require_permission("write")), db: Session = Depends(get_db)):
    """Upload a CSV (multipart 'file' field or raw text/csv). Invalid rows are skipped and reported."""
    filename = "uploaded.csv"
    if "multipart/form-data" in request.headers.get("content-type", ""):
        upload = (await request.form()).get("file")
        if upload is None:
            raise HTTPException(status_code=400, detail="Missing 'file' field in multipart upload")
        filename = getattr(upload, "filename", filename) or filename
        raw = await upload.read()
    else:
        raw = await request.body()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty CSV payload")
    if len(raw) > MAX_CSV_BYTES:
        raise HTTPException(status_code=413, detail="CSV too large (max 10 MB)")
    try:
        items = parse_transactions_csv_bytes(raw)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV payload: {exc}")

    valid, errors = split_valid_items(items)
    records = ingest_valid_rows(db, valid, models=_models_or_none(), user_id=user.id)
    return {
        "status": "stored",
        "filename": filename,
        "inserted_count": len(records),
        "skipped_invalid_rows": len(errors),
        "skipped_examples": errors[:5],
        "anomalies_detected": sum(1 for r in records if r.is_anomaly),
    }


@app.get("/transactions", tags=["transactions"])
def list_transactions(
    stock_code: Optional[str] = None,
    customer_id: Optional[str] = None,
    invoice_no: Optional[str] = None,
    country: Optional[str] = None,
    is_cancelled: Optional[bool] = None,
    is_anomaly: Optional[bool] = None,
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    user: User = Depends(require_permission("read")),
    db: Session = Depends(get_db),
):
    total, rows = query_transactions(
        db, stock_code=stock_code, customer_id=customer_id, invoice_no=invoice_no, country=country,
        is_cancelled=is_cancelled, is_anomaly=is_anomaly, start_date=start_date, end_date=end_date,
        limit=limit, offset=offset,
    )
    return {"total": total, "limit": limit, "offset": offset, "transactions": [serialize_transaction(r) for r in rows]}


@app.get("/transactions/{transaction_id}", tags=["transactions"])
def read_transaction(transaction_id: int, user: User = Depends(require_permission("read")), db: Session = Depends(get_db)):
    record = get_transaction(db, transaction_id)
    if not record:
        raise HTTPException(status_code=404, detail="Transaction not found")
    return serialize_transaction(record)


@app.patch("/transactions/{transaction_id}", tags=["transactions"])
def patch_transaction(
    transaction_id: int,
    payload: TransactionUpdate,
    user: User = Depends(require_permission("write")),
    db: Session = Depends(get_db),
):
    """UPDATE: correct quantity and/or unit price; derived fields and anomaly flag are recomputed."""
    record = get_transaction(db, transaction_id)
    if not record:
        raise HTTPException(status_code=404, detail="Transaction not found")
    if payload.quantity is None and payload.unit_price is None:
        raise HTTPException(status_code=400, detail="Provide quantity and/or unit_price")
    updated = update_transaction(db, record, quantity=payload.quantity, unit_price=payload.unit_price, models=_models_or_none())
    return {"status": "updated", "transaction": serialize_transaction(updated)}


@app.delete("/transactions/{transaction_id}", tags=["transactions"])
def remove_transaction(transaction_id: int, user: User = Depends(require_permission("delete")), db: Session = Depends(get_db)):
    record = get_transaction(db, transaction_id)
    if not record:
        raise HTTPException(status_code=404, detail="Transaction not found")
    delete_transaction(db, record)
    return {"status": "deleted", "id": transaction_id}


# -------------------- ANALYTICS (read) --------------------
@app.get("/analytics/summary", tags=["analytics"])
def analytics_summary(user: User = Depends(require_permission("read")), db: Session = Depends(get_db)):
    return get_analytics_summary(db)


@app.get("/analytics/products", tags=["analytics"])
def analytics_products(
    limit: int = Query(default=100, ge=1, le=1000), offset: int = Query(default=0, ge=0),
    user: User = Depends(require_permission("read")), db: Session = Depends(get_db),
):
    df = get_product_features_from_db(db)
    if df.empty:
        return {"total": 0, "products": []}
    df = df.sort_values("TotalRows", ascending=False)
    return {"total": len(df), "products": df.iloc[offset: offset + limit].round(4).to_dict(orient="records")}


@app.get("/analytics/customers", tags=["analytics"])
def analytics_customers(
    limit: int = Query(default=100, ge=1, le=1000), offset: int = Query(default=0, ge=0),
    user: User = Depends(require_permission("read")), db: Session = Depends(get_db),
):
    df = get_customer_features_from_db(db)
    if df.empty:
        return {"total": 0, "customers": []}
    df = df.sort_values("TotalInvoices", ascending=False)
    return {"total": len(df), "customers": df.iloc[offset: offset + limit].round(4).to_dict(orient="records")}


@app.get("/analytics/daily", tags=["analytics"])
def analytics_daily(user: User = Depends(require_permission("read")), db: Session = Depends(get_db)):
    df = get_daily_series_from_db(db)
    if df.empty:
        return {"days": 0, "series": []}
    df["Date"] = df["Date"].astype(str)
    return {"days": len(df), "series": df.round(2).to_dict(orient="records")}


@app.get("/analytics/financial-impact", tags=["analytics"])
def live_financial_impact(
    reduction_pct: float = Query(default=0.20, ge=0.0, le=1.0),
    user: User = Depends(require_permission("read")), db: Session = Depends(get_db),
):
    summary = get_analytics_summary(db)
    credit = summary["total_credit_volume"]
    return {
        "total_credit_volume": credit,
        "reduction_percentage": round(reduction_pct * 100, 2),
        "potential_saving": round(credit * reduction_pct, 2),
        "based_on_transactions": summary["total_transactions"],
    }


# -------------------- ML PREDICTIONS (manager / admin) --------------------
@app.get("/analytics/products/{stock_code}/risk", tags=["predictions"])
def live_product_risk(stock_code: str, user: User = Depends(require_permission("predict")), db: Session = Depends(get_db)):
    result = predict_product_risk_from_db(db, stock_code, load_ml_models(), user_id=user.id)
    if result is None:
        raise HTTPException(status_code=404, detail=f"No transactions found for StockCode '{stock_code}'")
    return result


@app.get("/analytics/customers/{customer_id}/risk", tags=["predictions"])
def live_customer_risk(customer_id: str, user: User = Depends(require_permission("predict")), db: Session = Depends(get_db)):
    result = predict_customer_return_from_db(db, customer_id, load_ml_models(), user_id=user.id)
    if result is None:
        raise HTTPException(status_code=404, detail=f"No transactions found for CustomerID '{customer_id}'")
    return result


@app.get("/predictions", tags=["predictions"])
def list_predictions(
    prediction_type: Optional[str] = None, entity_id: Optional[str] = None,
    limit: int = Query(default=100, ge=1, le=1000), offset: int = Query(default=0, ge=0),
    user: User = Depends(require_permission("read")), db: Session = Depends(get_db),
):
    """Audit log. Managers/admins see everyone's; analysts see only their own."""
    scope = None if has_permission(user, "predict") else user.id
    total, items = query_predictions(db, prediction_type=prediction_type, entity_id=entity_id, user_id=scope, limit=limit, offset=offset)
    return {"total": total, "limit": limit, "offset": offset, "predictions": items}


@app.post("/predict/product-risk", tags=["predictions"])
def product_risk(data: ProductInput, user: User = Depends(require_permission("predict")), db: Session = Depends(get_db)):
    result = predict_product_risk_manual(load_ml_models(), data.model_dump())
    log_prediction(db, prediction_type="product_risk", entity_id=None, input_data=data.model_dump(), result_data=result, user_id=user.id)
    return result


@app.post("/predict/customer-return", tags=["predictions"])
def customer_return(data: CustomerInput, user: User = Depends(require_permission("predict")), db: Session = Depends(get_db)):
    result = predict_customer_return_manual(load_ml_models(), data.model_dump())
    log_prediction(db, prediction_type="customer_return", entity_id=None, input_data=data.model_dump(), result_data=result, user_id=user.id)
    return result


@app.post("/predict/anomaly", tags=["predictions"])
def detect_anomaly(data: TransactionInput, user: User = Depends(require_permission("predict")), db: Session = Depends(get_db)):
    result = predict_anomaly_manual(load_ml_models(), data.model_dump())
    log_prediction(db, prediction_type="anomaly", entity_id=None, input_data=data.model_dump(), result_data=result, user_id=user.id)
    return result


@app.post("/financial-impact", tags=["predictions"])
def financial_impact(data: FinancialInput, user: User = Depends(require_permission("predict")), db: Session = Depends(get_db)):
    result = compute_financial_impact(data.total_credit, data.reduction_pct)
    log_prediction(db, prediction_type="financial_impact", entity_id=None, input_data=data.model_dump(), result_data=result, user_id=user.id)
    return result


# -------------------- FORECASTS (read) --------------------
@app.get("/forecast/sales", tags=["forecasts"])
def sales_forecast(days: int = Query(default=28, ge=1, le=365), user: User = Depends(require_permission("read"))):
    df = forecast_sales(load_ml_models(), days)
    df["ds"] = df["ds"].astype(str)
    return df.to_dict(orient="records")


@app.get("/forecast/cancellations", tags=["forecasts"])
def cancellation_forecast(days: int = Query(default=28, ge=1, le=365), user: User = Depends(require_permission("read"))):
    df = forecast_cancellations(load_ml_models(), days)
    df["ds"] = df["ds"].astype(str)
    return df.to_dict(orient="records")


def _models_or_none():
    """Anomaly scoring is optional for ingestion: store the row even if models are unavailable."""
    try:
        return load_ml_models()
    except ModelsUnavailableError:
        logger.warning("Models unavailable; storing transaction without anomaly score")
        return None
