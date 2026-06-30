import sqlite3
import os
from datetime import datetime

# Place the database in the root Jarvis folder
DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "jarvis_memory.db")

def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        # Table 1: Persistent Facts (key-value)
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS user_facts (
                key TEXT PRIMARY KEY,
                value TEXT,
                updated_at TIMESTAMP
            )
        ''')
        # Table 2: Conversation Logs (for debugging/reference)
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS conversation_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TIMESTAMP,
                user_message TEXT,
                assistant_message TEXT
            )
        ''')
        conn.commit()

# Initialize tables on import
init_db()

def save_fact(key: str, value: str) -> str:
    """Saves a permanent fact or preference about the user to memory (e.g., name, preferred units, location, favorites)."""
    print(f"🧠 Memory: Saving fact [{key} = {value}]")
    try:
        with sqlite3.connect(DB_PATH) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT OR REPLACE INTO user_facts (key, value, updated_at) VALUES (?, ?, ?)",
                (key, value, datetime.now())
            )
            conn.commit()
        return f"Successfully remembered that {key} is {value}."
    except Exception as e:
        return f"Failed to save fact: {e}"

def get_all_facts() -> dict:
    """Retrieves all stored key-value facts to inject into the system prompt."""
    facts = {}
    try:
        with sqlite3.connect(DB_PATH) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT key, value FROM user_facts")
            for row in cursor.fetchall():
                facts[row[0]] = row[1]
    except Exception as e:
        print(f"Error reading memory: {e}")
    return facts

def log_interaction(user_msg: str, assistant_msg: str):
    """Silently logs the full interaction for your own personal reference."""
    try:
        with sqlite3.connect(DB_PATH) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO conversation_logs (timestamp, user_message, assistant_message) VALUES (?, ?, ?)",
                (datetime.now(), user_msg, assistant_msg)
            )
            conn.commit()
    except Exception:
        pass
