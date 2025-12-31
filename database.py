import sqlite3
import csv
from datetime import datetime


DB_NAME = "predictions.db"


# ============================
# 🔹 Initialize Database
# ============================
def init_db():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    # Prediction logs table with user_id added
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS prediction_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            age TEXT,
            image_path TEXT,
            prediction TEXT,
            confidence REAL,
            user_id INTEGER,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # Users table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            email TEXT UNIQUE,
            password TEXT
        )
    """)

    conn.commit()
    conn.close()


# ============================
# 🔹 Prediction Logs Functions
# ============================
def insert_log(name, age, image_path, prediction, confidence, user_id):
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO prediction_logs 
        (name, age, image_path, prediction, confidence, user_id)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (name, age, image_path, prediction, confidence, user_id))
    conn.commit()
    conn.close()


def fetch_logs(limit=None, offset=0, where_clause=None, params=()):
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    query = "SELECT id, name, age, image_path, prediction, confidence, timestamp, user_id FROM prediction_logs"

    if where_clause:
        query += f" WHERE {where_clause}"

    query += " ORDER BY timestamp DESC"

    if limit:
        query += f" LIMIT {limit} OFFSET {offset}"

    cursor.execute(query, params)
    rows = cursor.fetchall()
    conn.close()
    return rows


def fetch_all_logs_count(where_clause=None, params=()):
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    query = "SELECT COUNT(*) FROM prediction_logs"

    if where_clause:
        query += f" WHERE {where_clause}"

    cursor.execute(query, params)
    count = cursor.fetchone()[0]
    conn.close()
    return count


def delete_log(log_id):
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM prediction_logs WHERE id = ?", (log_id,))
    conn.commit()
    conn.close()


def clear_logs():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM prediction_logs")
    conn.commit()
    conn.close()


def export_logs_to_csv(csv_path="prediction_logs_export.csv"):
    rows = fetch_logs()
    headers = ["id", "name", "age", "image_path", "prediction", "confidence", "timestamp", "user_id"]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)

    return csv_path


def stats_summary():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("SELECT prediction FROM prediction_logs")
    rows = cursor.fetchall()
    conn.close()

    category_counts = {"Benign": 0, "Malignant": 0}
    subtype_counts = {}

    for (pred,) in rows:
        if "(" in pred and ")" in pred:
            try:
                subtype = pred.split("(")[0].strip()
                category = pred.split("(")[1].split(")")[0].strip()
            except Exception:
                subtype = pred
                category = "Unknown"
        else:
            subtype = pred
            category = "Unknown"

        subtype_counts[subtype] = subtype_counts.get(subtype, 0) + 1

        if category in category_counts:
            category_counts[category] += 1
        else:
            category_counts[category] = 1

    return category_counts, subtype_counts


# ============================
# 🔹 USER ACCOUNT FUNCTIONS
# ============================
def create_user(name, email, password):
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    try:
        cursor.execute("""
            INSERT INTO users (name, email, password)
            VALUES (?, ?, ?)
        """, (name, email, password))
        conn.commit()
        conn.close()
        return True
    except sqlite3.IntegrityError:
        conn.close()
        return False


def validate_user(email, password):
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT id, name FROM users 
        WHERE email = ? AND password = ?
    """, (email, password))

    user = cursor.fetchone()
    conn.close()
    return user


def get_user(user_id):
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users WHERE id = ?", (user_id,))
    user = cursor.fetchone()
    conn.close()
    return user
