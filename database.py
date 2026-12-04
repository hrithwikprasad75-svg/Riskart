"""Database layer: normalized relational schema (SQLAlchemy 2.x).

Entity-relationship overview (3NF)::

    users 1───* prediction_logs
    users 1───* transactions            (created_by, nullable)
    countries 1───* invoices
    customers 1───* invoices            (customer_id nullable: guest checkout)
    invoices  1───* transactions        (an invoice has many line items)
    products  1───* transactions

Facts that depend only on the invoice (date, customer, country, cancelled flag)
live in ``invoices``; facts that depend only on the product (description) live
in ``products``. ``transactions`` stores line items plus a few *derived*
analytics columns (total/purchase/credit amount, anomaly flag) that are
persisted deliberately so aggregate queries stay fast.
"""
import os
from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    event,
    inspect,
    text,
)
from sqlalchemy.orm import DeclarativeBase, relationship, sessionmaker

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB_PATH = os.path.join(BASE_DIR, "sales_data.db")
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DEFAULT_DB_PATH}")
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = "postgresql+psycopg2://" + DATABASE_URL[len("postgres://"):]
elif DATABASE_URL.startswith("postgresql://"):
    DATABASE_URL = "postgresql+psycopg2://" + DATABASE_URL[len("postgresql://"):]

is_sqlite = DATABASE_URL.startswith("sqlite")
connect_args = {"check_same_thread": False} if is_sqlite else {}

engine = create_engine(DATABASE_URL, connect_args=connect_args, pool_pre_ping=True)

if is_sqlite:

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA journal_mode=WAL;")
        cursor.execute("PRAGMA synchronous=NORMAL;")
        cursor.execute("PRAGMA foreign_keys=ON;")  # enforce referential integrity
        cursor.close()


SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

ROLES = ("admin", "manager", "analyst")


class Base(DeclarativeBase):
    pass


def utc_now_naive() -> datetime:
    """Current UTC timestamp without tzinfo for consistent DB storage."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


class User(Base):
    """Application user with a role used for authorization (RBAC)."""

    __tablename__ = "users"
    __table_args__ = (
        CheckConstraint("role IN ('admin','manager','analyst')", name="ck_users_role"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(120), nullable=False)
    email = Column(String(255), nullable=False, unique=True, index=True)
    password_hash = Column(String(255), nullable=False)
    role = Column(String(16), nullable=False, default="analyst")
    is_active = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime, nullable=False, default=utc_now_naive)

    predictions = relationship("PredictionLog", back_populates="user")


class Country(Base):
    __tablename__ = "countries"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(128), nullable=False, unique=True, index=True)

    invoices = relationship("Invoice", back_populates="country")


class Customer(Base):
    __tablename__ = "customers"

    customer_id = Column(String(64), primary_key=True)
    created_at = Column(DateTime, nullable=False, default=utc_now_naive)

    invoices = relationship("Invoice", back_populates="customer")


class Product(Base):
    __tablename__ = "products"

    stock_code = Column(String(64), primary_key=True)
    description = Column(String(255), nullable=False, default="Unknown")

    transactions = relationship("TransactionRecord", back_populates="product")


class Invoice(Base):
    __tablename__ = "invoices"

    invoice_no = Column(String(64), primary_key=True)
    customer_id = Column(String(64), ForeignKey("customers.customer_id"), nullable=True, index=True)
    country_id = Column(Integer, ForeignKey("countries.id"), nullable=False, index=True)
    invoice_date = Column(DateTime, nullable=False, index=True)
    is_cancelled = Column(Boolean, nullable=False, default=False, index=True)

    customer = relationship("Customer", back_populates="invoices")
    country = relationship("Country", back_populates="invoices")
    items = relationship("TransactionRecord", back_populates="invoice")


class TransactionRecord(Base):
    """One invoice line item with derived analytics and anomaly enrichment."""

    __tablename__ = "transactions"
    __table_args__ = (
        CheckConstraint("quantity <> 0", name="ck_tx_quantity_nonzero"),
        CheckConstraint("unit_price >= 0", name="ck_tx_price_nonneg"),
        CheckConstraint("hour BETWEEN 0 AND 23", name="ck_tx_hour"),
    )

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    invoice_no = Column(String(64), ForeignKey("invoices.invoice_no"), nullable=False, index=True)
    stock_code = Column(String(64), ForeignKey("products.stock_code"), nullable=False, index=True)
    quantity = Column(Float, nullable=False)
    unit_price = Column(Float, nullable=False)

    # Derived fields (kept in sync by services.compute_derived)
    is_negative_quantity = Column(Boolean, nullable=False, default=False)
    is_return_like = Column(Boolean, nullable=False, default=False)
    total_amount = Column(Float, nullable=False, default=0.0)
    purchase_amount = Column(Float, nullable=False, default=0.0)
    credit_amount = Column(Float, nullable=False, default=0.0)
    hour = Column(Integer, nullable=False, default=0)

    # Real-time anomaly detection enrichment
    is_anomaly = Column(Boolean, nullable=False, default=False, index=True)
    anomaly_score = Column(Float, nullable=True)

    created_by = Column(Integer, ForeignKey("users.id"), nullable=True)
    created_at = Column(DateTime, nullable=False, default=utc_now_naive, index=True)
    updated_at = Column(DateTime, nullable=True)

    invoice = relationship("Invoice", back_populates="items")
    product = relationship("Product", back_populates="transactions")


class PredictionLog(Base):
    """Audit log of ML predictions, linked to the user who ran them."""

    __tablename__ = "prediction_logs"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True, index=True)
    prediction_type = Column(String(64), nullable=False, index=True)
    entity_id = Column(String(128), nullable=True, index=True)
    input_payload = Column(Text, nullable=False)
    result_payload = Column(Text, nullable=False)
    created_at = Column(DateTime, nullable=False, default=utc_now_naive, index=True)

    user = relationship("User", back_populates="predictions")


def _migrate_legacy_schema() -> None:
    """Upgrade a pre-normalization database (single wide ``transactions`` table).

    Old rows are moved into the new tables; the old table is kept as
    ``transactions_legacy`` so nothing is lost.
    """
    insp = inspect(engine)
    if "transactions" not in insp.get_table_names():
        return
    cols = {c["name"] for c in insp.get_columns("transactions")}
    if "invoice_no" not in cols or "customer_id" not in cols:
        return  # already the new layout

    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS transactions_legacy"))
        conn.execute(text("ALTER TABLE transactions RENAME TO transactions_legacy"))
        if "prediction_logs" in insp.get_table_names():
            pcols = {c["name"] for c in insp.get_columns("prediction_logs")}
            if "user_id" not in pcols:
                conn.execute(text("ALTER TABLE prediction_logs ADD COLUMN user_id INTEGER REFERENCES users(id)"))
        # old indexes keep their names on the renamed table; drop to avoid clashes
        for row in conn.execute(text("SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='transactions_legacy' AND name LIKE 'ix_transactions_%'")).fetchall():
            conn.execute(text(f'DROP INDEX IF EXISTS "{row[0]}"'))

    Base.metadata.create_all(bind=engine)

    with engine.begin() as conn:
        conn.execute(text("INSERT OR IGNORE INTO countries(name) SELECT DISTINCT country FROM transactions_legacy"))
        conn.execute(text(
            "INSERT OR IGNORE INTO customers(customer_id, created_at) "
            "SELECT DISTINCT customer_id, CURRENT_TIMESTAMP FROM transactions_legacy WHERE customer_id IS NOT NULL"
        ))
        conn.execute(text(
            "INSERT OR IGNORE INTO products(stock_code, description) "
            "SELECT stock_code, MIN(description) FROM transactions_legacy GROUP BY stock_code"
        ))
        conn.execute(text(
            "INSERT OR IGNORE INTO invoices(invoice_no, customer_id, country_id, invoice_date, is_cancelled) "
            "SELECT t.invoice_no, MIN(t.customer_id), MIN(c.id), MIN(t.invoice_date), MAX(t.is_cancelled) "
            "FROM transactions_legacy t JOIN countries c ON c.name = t.country GROUP BY t.invoice_no"
        ))
        conn.execute(text(
            "INSERT INTO transactions(invoice_no, stock_code, quantity, unit_price, is_negative_quantity, "
            "is_return_like, total_amount, purchase_amount, credit_amount, hour, is_anomaly, anomaly_score, created_at) "
            "SELECT invoice_no, stock_code, quantity, unit_price, is_negative_quantity, is_return_like, "
            "total_amount, purchase_amount, credit_amount, hour, is_anomaly, anomaly_score, created_at "
            "FROM transactions_legacy WHERE quantity <> 0 AND unit_price >= 0"
        ))


def init_db() -> None:
    """Create tables if missing and migrate an old-style database if found."""
    if is_sqlite:
        _migrate_legacy_schema()
        Base.metadata.create_all(bind=engine)
        return
    if DATABASE_URL.startswith("postgresql"):
        with engine.begin() as conn:
            conn.execute(text("SELECT pg_advisory_xact_lock(847291)"))
            Base.metadata.create_all(bind=conn)
        return
    Base.metadata.create_all(bind=engine)


def get_db():
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
