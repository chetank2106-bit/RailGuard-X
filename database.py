import sqlite3
from datetime import datetime


DB_NAME = "railguard.db"


def create_database():

    conn = sqlite3.connect(DB_NAME)

    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS security_events (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            timestamp TEXT,

            event_type TEXT,

            object_type TEXT,

            camera_risk INTEGER,

            sensor_risk INTEGER,

            final_risk INTEGER,

            risk_level TEXT
        )
    """)

    conn.commit()
    conn.close()


def save_event(
    event_type,
    object_type,
    camera_risk,
    sensor_risk,
    final_risk,
    risk_level
):

    conn = sqlite3.connect(DB_NAME)

    cursor = conn.cursor()

    timestamp = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    cursor.execute("""
        INSERT INTO security_events
        (
            timestamp,
            event_type,
            object_type,
            camera_risk,
            sensor_risk,
            final_risk,
            risk_level
        )

        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        timestamp,
        event_type,
        object_type,
        camera_risk,
        sensor_risk,
        final_risk,
        risk_level
    ))

    conn.commit()
    conn.close()


def get_events():

    conn = sqlite3.connect(DB_NAME)

    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            id,
            timestamp,
            event_type,
            object_type,
            camera_risk,
            sensor_risk,
            final_risk,
            risk_level

        FROM security_events

        ORDER BY id DESC
    """)

    events = cursor.fetchall()

    conn.close()

    return events


def clear_events():

    conn = sqlite3.connect(DB_NAME)

    cursor = conn.cursor()

    cursor.execute(
        "DELETE FROM security_events"
    )

    conn.commit()
    conn.close()


if __name__ == "__main__":

    create_database()

    print("RailGuard-X Database Ready!")

    save_event(
        "TEST EVENT",
        "backpack",
        70,
        65,
        83,
        "HIGH"
    )

    events = get_events()

    print("\nStored Events:")

    for event in events:
        print(event)

#end