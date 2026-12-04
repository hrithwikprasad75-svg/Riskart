from conftest import TX


def test_first_user_is_admin_others_analyst(client):
    r1 = client.post("/auth/register", json={"name": "A", "email": "a@x.com", "password": "Passw0rd!x"})
    r2 = client.post("/auth/register", json={"name": "B", "email": "b@x.com", "password": "Passw0rd!x"})
    assert r1.json()["role"] == "admin" and r2.json()["role"] == "analyst"


def test_register_validation(client):
    assert client.post("/auth/register", json={"name": "A", "email": "bad", "password": "Passw0rd!x"}).status_code == 422
    assert client.post("/auth/register", json={"name": "A", "email": "a@x.com", "password": "short"}).status_code == 422
    assert client.post("/auth/register", json={"name": "A", "email": "a@x.com", "password": "onlyletters"}).status_code == 400


def test_duplicate_email_conflict(client):
    body = {"name": "A", "email": "a@x.com", "password": "Passw0rd!x"}
    client.post("/auth/register", json=body)
    assert client.post("/auth/register", json=body).status_code == 409


def test_login_wrong_password(client, tokens):
    r = client.post("/auth/login", data={"username": "admin@x.com", "password": "nope-nope1"})
    assert r.status_code == 401


def test_protected_routes_need_token(client):
    assert client.get("/transactions").status_code == 401
    assert client.get("/transactions", headers={"Authorization": "Bearer garbage"}).status_code == 401


def test_me(client, tokens):
    assert client.get("/auth/me", headers=tokens["manager"]).json()["role"] == "manager"


def test_role_matrix(client, tokens):
    a, m, an = tokens["admin"], tokens["manager"], tokens["analyst"]
    # analyst: read only
    assert client.get("/transactions", headers=an).status_code == 200
    assert client.post("/transactions", json=TX, headers=an).status_code == 403
    assert client.post("/predict/anomaly", json={"Quantity": 1, "UnitPrice": 1, "TotalAmount": 1, "Hour": 1}, headers=an).status_code == 403
    # manager: write + predict, but no delete / user admin
    tid = client.post("/transactions", json=TX, headers=m).json()["transaction"]["id"]
    assert client.delete(f"/transactions/{tid}", headers=m).status_code == 403
    assert client.get("/users", headers=m).status_code == 403
    # admin: everything
    assert client.get("/users", headers=a).status_code == 200
    assert client.delete(f"/transactions/{tid}", headers=a).status_code == 200


def test_admin_cannot_demote_self_and_deactivated_user_blocked(client, tokens):
    a = tokens["admin"]
    me = client.get("/auth/me", headers=a).json()
    assert client.patch(f"/users/{me['id']}", json={"role": "analyst"}, headers=a).status_code == 400
    an_id = client.get("/auth/me", headers=tokens["analyst"]).json()["id"]
    client.patch(f"/users/{an_id}", json={"is_active": False}, headers=a)
    assert client.get("/transactions", headers=tokens["analyst"]).status_code == 401
    assert client.post("/auth/login", data={"username": "analyst@x.com", "password": "Passw0rd!x"}).status_code == 401
