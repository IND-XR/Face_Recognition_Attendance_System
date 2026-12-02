
import os
import psycopg
from dotenv import load_dotenv

load_dotenv()

try:
    with psycopg.connect(
        host=os.getenv("DB_HOST"),
        port=os.getenv("DB_PORT", "5432"),
        dbname=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        sslmode=os.getenv("DB_SSLMODE", "require"),
        connect_timeout=10
    ) as connection:

        print("Successfully connected to Supabase PostgreSQL")

        with connection.cursor() as cursor:

            cursor.execute("SELECT current_database()")
            print("Database:", cursor.fetchone()[0])

            cursor.execute("""
                SELECT table_name
                FROM information_schema.tables
                WHERE table_schema = 'public'
                AND table_type = 'BASE TABLE'
                ORDER BY table_name
            """)

            tables = cursor.fetchall()

            print("\nAvailable Tables:")

            for table in tables:
                print("-", table[0])

            print("\nTotal Tables:", len(tables))

except psycopg.Error as e:
    print("Database connection failed:", e)
