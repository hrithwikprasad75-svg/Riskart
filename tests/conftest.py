import os
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest

_tmp = tempfile.mkdtemp()
os.environ["DATABASE_URL"] = f"sqlite:///{_tmp}/test.db"
os.environ["SECRET_KEY"] = "test-secret"
os.environ["PBKDF2_ITERATIONS"] = "1000"  # fast hashing in tests
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from fastapi.testclient import TestClient  # noqa: E402

import services  # noqa: E402
from database import Base, engine  # noqa: E402


# ---- lightweight fake models with the same interface as the real pickles ----
class _Scaler:
    def transform(self, X):
        return np.asarray(X, dtype=float)


class _IsoForest:
    def predict(self, X):  # anything with total > 1000 is "unusual"
        return np.where(X[:, 2] > 1000, -1, 1)

    def score_samples(self, X):
        return -np.abs(X[:, 2]) / 10000


class _RiskModel:
    def predict(self, X):
        return np.where(X.iloc[:, 0] > 0.3, 2, 0)


class _LabelEnc:
    def inverse_transform(self, y):
        return np.array(["Low", "Medium", "High"])[np.asarray(y)]


class _CustModel:
    def predict_proba(self, X):
        p = np.clip(X["CancellationRate"].to_numpy(), 0, 1)
        return np.column_stack([1 - p, p])


class _Prophet:
    def make_future_dataframe(self, periods):
        return pd.DataFrame({"ds": pd.date_range("2026-01-01", periods=periods + 10)})

    def predict(self, df):
        return df.assign(yhat=1.0, yhat_lower=0.5, yhat_upper=1.5)


def fake_models():
    return {
        "m1": {"model": _RiskModel(), "label_encoder": _LabelEnc(),
               "features": ["CancellationRowRate", "CreditToPurchaseRatio", "AvgUnitPrice",
                            "TotalInvoices", "TotalPurchaseAmount", "NegativeQuantityRows"]},
        "m2": {"model": _CustModel(), "threshold": 0.4,
               "features": ["TotalInvoices", "CancellationInvoices", "CancellationRate",
                            "TotalPurchaseAmount", "AvgPurchaseValue"]},
        "m3": _Prophet(), "m4": _Prophet(),
        "m6": {"scaler": _Scaler(), "model": _IsoForest(), "features": ["Quantity", "UnitPrice", "TotalAmount", "Hour"]},
    }


@pytest.fixture(autouse=True)
def fresh_db():
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    services.set_models_for_testing(fake_models())
    yield


@pytest.fixture()
def client():
    from main import app
    with TestClient(app) as c:  # lifespan runs init_db()
        yield c


def _register_login(client, email, role=None, admin_token=None):
    client.post("/auth/register", json={"name": email.split("@")[0], "email": email, "password": "Passw0rd!x"})
    uid = client.post("/auth/login", data={"username": email, "password": "Passw0rd!x"}).json()
    return uid


@pytest.fixture()
def tokens(client):
    """admin (first registered), manager and analyst, each as an auth header dict."""
    admin = _register_login(client, "admin@x.com")
    ah = {"Authorization": f"Bearer {admin['access_token']}"}
    out = {"admin": ah}
    for role in ("manager", "analyst"):
        u = _register_login(client, f"{role}@x.com")
        if role != "analyst":
            client.patch(f"/users/{u['user']['id']}", json={"role": role}, headers=ah)
        out[role] = {"Authorization": f"Bearer {u['access_token']}"}
    return out


TX = {"invoice_no": "536365", "stock_code": "85123A", "description": "HEART HOLDER", "quantity": 6,
      "unit_price": 2.55, "customer_id": "17850", "country": "United Kingdom",
      "invoice_date": "2026-03-01T08:26:00"}
