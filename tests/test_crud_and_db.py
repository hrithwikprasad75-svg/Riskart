from sqlalchemy import inspect, text

from conftest import TX
from database import engine


def test_schema_is_normalized():
    names = set(inspect(engine).get_table_names())
    assert {"users", "countries", "customers", "products", "invoices", "transactions", "prediction_logs"} <= names
    fks = {t: {fk["referred_table"] for fk in inspect(engine).get_foreign_keys(t)} for t in names}
    assert fks["transactions"] >= {"invoices", "products", "users"}
    assert fks["invoices"] >= {"customers", "countries"}
    assert "users" in fks["prediction_logs"]


def test_create_read_update_delete(client, tokens):
    m, a = tokens["manager"], tokens["admin"]
    r = client.post("/transactions", json=TX, headers=m)
    assert r.status_code == 201
    tx = r.json()["transaction"]
    assert tx["total_amount"] == 15.3 and tx["country"] == "United Kingdom" and tx["created_by"] is not None
    tid = tx["id"]

    assert client.get(f"/transactions/{tid}", headers=m).json()["description"] == "HEART HOLDER"

    up = client.patch(f"/transactions/{tid}", json={"quantity": 500, "unit_price": 3.0}, headers=m).json()["transaction"]
    assert up["total_amount"] == 1500.0 and up["is_anomaly"] is True and up["updated_at"]

    assert client.delete(f"/transactions/{tid}", headers=a).status_code == 200
    assert client.get(f"/transactions/{tid}", headers=m).status_code == 404
    with engine.connect() as c:  # orphan invoice removed
        assert c.execute(text("select count(*) from invoices")).scalar() == 0


def test_reference_rows_are_shared(client, tokens):
    m = tokens["manager"]
    client.post("/transactions", json=TX, headers=m)
    client.post("/transactions", json={**TX, "invoice_no": "536366", "quantity": 2}, headers=m)
    client.post("/transactions", json={**TX, "quantity": 3}, headers=m)  # same invoice, another line
    with engine.connect() as c:
        q = lambda t: c.execute(text(f"select count(*) from {t}")).scalar()
        assert (q("transactions"), q("invoices"), q("products"), q("customers"), q("countries")) == (3, 2, 1, 1, 1)


def test_foreign_keys_enforced():
    import sqlite3
    with engine.connect() as c:
        try:
            c.execute(text("insert into transactions(invoice_no, stock_code, quantity, unit_price, is_negative_quantity,"
                           "is_return_like,total_amount,purchase_amount,credit_amount,hour,is_anomaly,created_at) "
                           "values('X','Y',1,1,0,0,1,1,0,1,0,CURRENT_TIMESTAMP)"))
            c.commit()
            assert False, "FK violation was not rejected"
        except Exception as e:
            assert "FOREIGN KEY" in str(e).upper()


def test_validation_errors(client, tokens):
    m = tokens["manager"]
    assert client.post("/transactions", json={**TX, "quantity": 0}, headers=m).status_code == 422
    assert client.post("/transactions", json={**TX, "unit_price": -1}, headers=m).status_code == 422
    assert client.post("/transactions", json={**TX, "invoice_no": ""}, headers=m).status_code == 422
    assert client.patch("/transactions/999", json={"quantity": 1}, headers=m).status_code == 404
    assert client.patch("/transactions/1", json={}, headers=m).status_code in (400, 404)
    assert client.get("/transactions/abc", headers=m).status_code == 422


def test_cancelled_invoice_flags_and_filters(client, tokens):
    m = tokens["manager"]
    client.post("/transactions", json={**TX, "invoice_no": "C536379", "quantity": -2}, headers=m)
    client.post("/transactions", json=TX, headers=m)
    rows = client.get("/transactions", params={"is_cancelled": True}, headers=m).json()
    assert rows["total"] == 1 and rows["transactions"][0]["credit_amount"] == 5.1
    assert client.get("/transactions", params={"country": "United Kingdom"}, headers=m).json()["total"] == 2


def test_csv_upload_skips_bad_rows(client, tokens):
    csv = ("InvoiceNo,StockCode,Description,Quantity,InvoiceDate,UnitPrice,CustomerID,Country\n"
           "536365,85123A,HEART,6,2026-03-01 08:26:00,2.55,17850,United Kingdom\n"
           "536366,22633,HAND WARMER,0,2026-03-01 08:28:00,1.85,17850,United Kingdom\n"
           "536367,22632,ADJUST,3,2026-03-01 08:30:00,-5,,United Kingdom\n")
    r = client.post("/transactions/upload-csv", files={"file": ("t.csv", csv, "text/csv")}, headers=tokens["manager"])
    assert r.status_code == 201
    body = r.json()
    assert body["inserted_count"] == 1 and body["skipped_invalid_rows"] == 2
    assert client.post("/transactions/upload-csv", files={"file": ("t.csv", "a,b\n1,2", "text/csv")}, headers=tokens["manager"]).status_code == 400


def test_batch_is_atomic(client, tokens):
    m = tokens["manager"]
    bad = {"transactions": [TX, {**TX, "invoice_no": "7", "stock_code": "  "}]}
    assert client.post("/transactions/batch", json=bad, headers=m).status_code in (400, 422)
    assert client.get("/transactions", headers=m).json()["total"] == 0
