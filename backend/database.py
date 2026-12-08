import json
import sqlite3
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATABASE_PATH = OUTPUT_DIR / "agent.db"


def get_connection():
    """Return a connection after ensuring database tables exist."""

    db = sqlite3.connect(DATABASE_PATH)
    db.row_factory = sqlite3.Row

    db.execute("""
        CREATE TABLE IF NOT EXISTS audit_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            event TEXT NOT NULL,
            details TEXT
        )
    """)

    db.execute("""
        CREATE TABLE IF NOT EXISTS pending_actions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            tool_name TEXT NOT NULL,
            arguments TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            timestamp TEXT NOT NULL,
            result TEXT
        )
    """)
    columns = db.execute("PRAGMA table_info(pending_actions)").fetchall()

    column_names = [column["name"] for column in columns]

    if "result" not in column_names:
        db.execute("ALTER TABLE pending_actions ADD COLUMN result TEXT")

    db.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            timestamp TEXT NOT NULL
        )
    """)

    db.commit()
    return db


def init_db():
    """Initialize the database."""

    db = get_connection()
    db.close()

    print(f"Database initialized: {DATABASE_PATH}")


def audit(event, details):
    """Store a timestamped audit event."""

    db = get_connection()

    try:
        db.execute(
            """
            INSERT INTO audit_logs(timestamp, event, details)
            VALUES (?, ?, ?)
            """,
            (
                datetime.now().isoformat(),
                str(event),
                json.dumps(details, default=str),
            ),
        )
        db.commit()

    finally:
        db.close()


def create_pending(tool_name, arguments):
    """Create an action waiting for human approval."""

    db = get_connection()

    try:
        cursor = db.execute(
            """
            INSERT INTO pending_actions
            (tool_name, arguments, status, timestamp)
            VALUES (?, ?, 'pending', ?)
            """,
            (
                tool_name,
                json.dumps(arguments, default=str),
                datetime.now().isoformat(),
            ),
        )

        db.commit()
        return cursor.lastrowid

    finally:
        db.close()


def get_pending(action_id):
    """Retrieve an action and decode its JSON arguments."""

    db = get_connection()

    try:
        row = db.execute(
            """
            SELECT * FROM pending_actions
            WHERE id = ?
            """,
            (action_id,),
        ).fetchone()

        if row is None:
            return None

        action = dict(row)
        action["arguments"] = json.loads(action["arguments"])

        return action

    finally:
        db.close()


def resolve_pending(action_id, status, result=None):
    """Resolve an approval request exactly once."""

    db = get_connection()

    try:
        cursor = db.execute(
            """
            UPDATE pending_actions
            SET status = ?, result = ?
            WHERE id = ? AND status = 'pending'
            """,
            (
                status,
                json.dumps(result, default=str) if result is not None else None,
                action_id,
            ),
        )

        db.commit()
        return cursor.rowcount == 1

    finally:
        db.close()


def save_history(session_id, role, content):
    """Save one message in a conversation."""

    db = get_connection()

    try:
        db.execute(
            """
            INSERT INTO sessions
            (session_id, role, content, timestamp)
            VALUES (?, ?, ?, ?)
            """,
            (
                session_id,
                role,
                str(content),
                datetime.now().isoformat(),
            ),
        )

        db.commit()

    finally:
        db.close()


def get_history(session_id, limit=20):
    """Retrieve the most recent conversation messages."""

    db = get_connection()

    try:
        rows = db.execute(
            """
            SELECT role, content, timestamp
            FROM sessions
            WHERE session_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (session_id, limit),
        ).fetchall()

        return [dict(row) for row in reversed(rows)]

    finally:
        db.close()


if __name__ == "__main__":
    print("=" * 50)
    print("DAY 5 - DATABASE STANDALONE TEST")
    print("=" * 50)

    init_db()

    test_session = "database_smoke_test"

    audit("database_test", {"message": "Audit logging works"})

    action_id = create_pending(
        "mock_test_tool",
        {"query": "Sample approval"},
    )

    print("Pending action:", get_pending(action_id))

    resolved = resolve_pending(
        action_id,
        "rejected",
        {"reason": "Standalone test"},
    )

    print("Action resolved:", resolved)

    save_history(test_session, "user", "Test question")
    save_history(test_session, "assistant", "Test answer")

    print("Session history:", get_history(test_session))
    print("Database standalone test completed.")
