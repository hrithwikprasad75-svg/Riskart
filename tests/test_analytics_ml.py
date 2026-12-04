from conftest import TX


def _seed(client, h):
    rows = [
        {**TX, "invoice_no": "1001", "quantity": 10},
        {**TX, "invoice_no": "1002", "quantity": 5, "stock_code": "22423", "description": "CAKESTAND"},
        {**TX, "invoice_no": "C1003", "quantity": -4},
        {**TX, "invoice_no": "1004", "quantity": 400, "unit_price": 12.0},
    ]
    assert client.post("/transactions/batch", json={"transactions": rows}, headers=h).status_code == 201


def test_summary_and_daily(client, tokens):
    _seed(client, tokens["manager"])
    s = client.get("/analytics/summary", headers=tokens["analyst"]).json()
    assert s["total_transactions"] == 4 and s["cancelled_transactions"] == 1
    assert s["unique_products"] == 2 and s["unique_customers"] == 1 and s["anomalous_transactions"] == 1
    assert s["total_credit_volume"] == 10.2
    assert client.get("/analytics/daily", headers=tokens["analyst"]).json()["days"] == 1


def test_live_risk_predictions_logged_with_user(client, tokens):
    _seed(client, tokens["manager"])
    p = client.get("/analytics/products/85123A/risk", headers=tokens["manager"])
    c = client.get("/analytics/customers/17850/risk", headers=tokens["manager"])
    assert p.status_code == 200 and p.json()["product_risk"] in ("Low", "Medium", "High")
    assert c.status_code == 200 and c.json()["risk"] in ("High", "Low")
    assert client.get("/analytics/products/NOPE/risk", headers=tokens["manager"]).status_code == 404
    logs = client.get("/predictions", headers=tokens["admin"]).json()
    assert logs["total"] == 2 and logs["predictions"][0]["user"] == "manager@x.com"


def test_analyst_sees_only_own_prediction_logs(client, tokens):
    client.post("/financial-impact", json={"total_credit": 1000, "reduction_pct": 0.2}, headers=tokens["manager"])
    assert client.get("/predictions", headers=tokens["analyst"]).json()["total"] == 0
    assert client.get("/predictions", headers=tokens["manager"]).json()["total"] == 1


def test_manual_prediction_endpoints_and_validation(client, tokens):
    m = tokens["manager"]
    assert client.post("/predict/anomaly", json={"Quantity": 100, "UnitPrice": 20, "TotalAmount": 2000, "Hour": 3}, headers=m).json()["anomaly"] is True
    assert client.post("/predict/anomaly", json={"Quantity": 1, "UnitPrice": 1, "TotalAmount": 1, "Hour": 99}, headers=m).status_code == 422
    r = client.post("/predict/customer-return", json={"TotalInvoices": 10, "CancellationInvoices": 6, "CancellationRate": 0.6,
                                                       "TotalPurchaseAmount": 100, "AvgPurchaseValue": 10}, headers=m)
    assert r.json()["risk"] == "High"
    assert client.post("/financial-impact", json={"total_credit": 1000, "reduction_pct": 0.25}, headers=m).json()["potential_saving"] == 250
    assert client.post("/financial-impact", json={"total_credit": 1000, "reduction_pct": 2}, headers=m).status_code == 422


def test_forecasts(client, tokens):
    r = client.get("/forecast/sales", params={"days": 7}, headers=tokens["analyst"])
    assert r.status_code == 200 and len(r.json()) == 7
    assert len(client.get("/forecast/cancellations", params={"days": 5}, headers=tokens["analyst"]).json()) == 5
    assert client.get("/forecast/sales", params={"days": 0}, headers=tokens["analyst"]).status_code == 422


def test_models_unavailable_returns_503(client, tokens, monkeypatch):
    import services
    services.set_models_for_testing(None)
    monkeypatch.setattr(services, "MODEL_DIR", "/nonexistent")
    monkeypatch.setattr(services, "BASE_DIR", "/nonexistent")
    r = client.post("/predict/anomaly", json={"Quantity": 1, "UnitPrice": 1, "TotalAmount": 1, "Hour": 1}, headers=tokens["manager"])
    assert r.status_code == 503
    # ingestion still works without models
    assert client.post("/transactions", json=TX, headers=tokens["manager"]).status_code == 201
