# Product Return & Cancellation Intelligence — Sales Manager Platform

Secure retail analytics platform: **FastAPI** backend + **Streamlit** dashboard + **SQL database** + **5 ML models**
(UCI Online Retail data, GBP).

## 1. Quick start
```bash
pip install -r requirements.txt
python seed_demo.py                       # optional: demo users (admin/manager/analyst @demo.com, password Demo@1234)
uvicorn main:app --reload                 # API  -> http://localhost:8000/docs  (Swagger, use the Authorize button)
streamlit run dashboard.py                # UI   -> http://localhost:8501
pytest -q                                 # 28 automated tests
```
Docker: `cp .env.example .env && docker compose up --build` (API :8000, dashboard :8501, shared volume).
Set `SECRET_KEY` in production (a local key file is auto-generated for development).

## 2. Architecture
```
 Streamlit dashboard ──┐                    ┌── models/*.pkl  (IsolationForest, classifiers, Prophet x2)
                       ├─► services.py ─────┤
 FastAPI (JWT + RBAC) ─┘   (business logic) └── SQLAlchemy ─► SQLite / PostgreSQL
        security.py: PBKDF2 hashing, JWT, role permissions
```
`database.py` schema · `security.py` auth/RBAC · `services.py` ingestion, CRUD, analytics, ML · `main.py` REST API · `dashboard.py` UI.

## 3. Database design (3NF)
```mermaid
erDiagram
    users ||--o{ prediction_logs : runs
    users ||--o{ transactions : creates
    countries ||--o{ invoices : "ships to"
    customers ||--o{ invoices : places
    invoices ||--|{ transactions : contains
    products ||--o{ transactions : "sold as"
    users { int id PK  string email UK  string password_hash  string role  bool is_active }
    countries { int id PK  string name UK }
    customers { string customer_id PK }
    products { string stock_code PK  string description }
    invoices { string invoice_no PK  string customer_id FK  int country_id FK  datetime invoice_date  bool is_cancelled }
    transactions { int id PK  string invoice_no FK  string stock_code FK  float quantity  float unit_price  float total_amount  bool is_anomaly  int created_by FK }
    prediction_logs { int id PK  int user_id FK  string prediction_type  text input_payload  text result_payload }
```
* Invoice-level facts (date, customer, country, cancelled) are stored once per invoice; product description once per product → no repeated data.
* **Integrity:** foreign keys enforced (`PRAGMA foreign_keys=ON`), `CHECK` constraints (role, quantity ≠ 0, price ≥ 0, hour 0-23), unique email, API-level validation.
* **CRUD:** Create (`POST /transactions`, batch, CSV) · Read (filters + pagination) · **Update** (`PATCH /transactions/{id}` recomputes totals + anomaly flag) · Delete (admin; orphan invoice removed).
* Derived columns (`total_amount`, `credit_amount`, …) are stored deliberately for fast aggregation, and recomputed by one function.
* An existing old-style database is **migrated automatically** on start (old table kept as `transactions_legacy`).

## 4. Stakeholders, roles & workflow
| Role | Who | Can do |
|---|---|---|
| **Analyst** | BI / ops staff | View data, analytics, forecasts, flagged anomalies, own prediction history (read-only) |
| **Sales Manager** | primary stakeholder | + ingest (form, batch, CSV), correct transactions, run risk / anomaly / financial predictions |
| **Admin** | IT / owner | + delete records, manage users and roles |

Register (first account = admin, later accounts = analyst) → sign in (JWT / session) → admin promotes users → manager uploads data →
dashboards, risk scores and forecasts → decisions (e.g. review high-risk products before re-ordering). Every prediction is logged with the user who ran it.

## 5. Features
Live KPIs · real-time + CSV ingestion with automatic anomaly scoring · product return-risk and customer-risk prediction (from live DB features or manual input) ·
sales and cancellation forecasts (Prophet) · unusual-transaction detection (Isolation Forest) · financial-impact what-if · audit log · full CRUD.

## 6. Testing (28 tests)
Auth + registration rules, role matrix (401/403), user admin, CRUD, FK/normalization checks, CSV skipping of bad rows, atomic batches,
analytics numbers, prediction logging, forecasts, 503 when models are missing, and Streamlit UI smoke tests per role (`pytest -q`).

## 7. Future scope
PostgreSQL + Alembic migrations · scheduled model retraining · email alerts on anomalies · refresh tokens / rate-limiting · per-region dashboards.
