"""Administration from the command line.

    python -m backend.manage create-user NAME --role clinician
    python -m backend.manage seed-demo
    python -m backend.manage import-vitaldb --count 5 --seed 1
"""
from __future__ import annotations

import argparse
import getpass
import json
import sys
from pathlib import Path

from sqlalchemy import select

from backend import auth
from backend.db import database_url, make_sessions
from backend.db_schemas import PatientCreate
from backend.models import LabRecord, Patient, User

DEMO_FILE = Path("examples/demo_patient.json")


def create_user(sessions, username: str, password: str, role: str) -> None:
    if len(password) < auth.MIN_PASSWORD:
        raise ValueError(f"The password needs at least {auth.MIN_PASSWORD} characters.")
    if role not in auth.ROLES or not 1 <= len(username) <= 64:
        raise ValueError("Invalid username or role.")
    with sessions() as session:
        if session.scalar(select(User).where(User.username == username)):
            raise ValueError("This username already exists.")
        session.add(User(username=username, role=role,
                         password_hash=auth.hash_password(password)))
        auth.audit(session, None, "user_created", username)
        session.commit()


def seed_demo(sessions, path: Path = DEMO_FILE) -> bool:
    data = json.loads(path.read_text(encoding="utf-8"))
    body = PatientCreate(reference=data["patient_reference"], synthetic=True,
                         patient=data["patient"], labs=data["labs"])
    with sessions() as session:
        if session.scalar(select(Patient).where(Patient.reference == body.reference)):
            return False
        session.add(Patient(
            reference=body.reference, clinical=body.patient.model_dump(exclude_none=True),
            labs=[LabRecord(**lab.model_dump()) for lab in body.labs]))
        session.commit()
    return True


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="SurgiAlert administration")
    commands = parser.add_subparsers(dest="command", required=True)
    user = commands.add_parser("create-user")
    user.add_argument("username")
    user.add_argument("--role", choices=auth.ROLES, default="clinician")
    commands.add_parser("seed-demo")
    real = commands.add_parser("import-vitaldb")
    real.add_argument("--count", type=int, default=5)
    real.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)
    sessions = make_sessions()
    try:
        if args.command == "create-user":
            password = getpass.getpass("Password (not shown while typing): ")
            if password != getpass.getpass("Repeat password: "):
                raise ValueError("The passwords are different.")
            create_user(sessions, args.username, password, args.role)
            print(f"User {args.username} ({args.role}) created in {database_url()}")
        elif args.command == "import-vitaldb":
            from backend.vitaldb_import import import_cases
            added = import_cases(sessions, args.count, args.seed)
            print(f"Imported {len(added)} real VitalDB cases: {', '.join(added) or 'none'}")
        else:
            print("Demo patient added." if seed_demo(sessions) else "Demo patient already there.")
    except (ValueError, FileNotFoundError) as error:
        sys.exit(f"ERROR: {error}")


if __name__ == "__main__":
    main()