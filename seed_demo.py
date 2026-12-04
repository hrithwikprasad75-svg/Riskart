"""Create demo accounts (one per role) for presentations. Run once: python seed_demo.py"""
from database import SessionLocal, init_db
from security import create_user, get_user_by_email

DEMO_PASSWORD = "Demo@1234"  # demo only - change or delete these accounts in production
USERS = [
    ("Demo Admin", "admin@demo.com", "admin"),
    ("Demo Sales Manager", "manager@demo.com", "manager"),
    ("Demo Analyst", "analyst@demo.com", "analyst"),
]

if __name__ == "__main__":
    init_db()
    with SessionLocal() as db:
        for name, email, role in USERS:
            if get_user_by_email(db, email):
                print(f"exists : {email}")
                continue
            u = create_user(db, name=name, email=email, password=DEMO_PASSWORD, role=role)
            print(f"created: {u.email:20s} role={u.role}")
    print(f"Password for all demo accounts: {DEMO_PASSWORD}")
