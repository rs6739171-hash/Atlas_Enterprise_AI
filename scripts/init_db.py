"""Initialize Atlas tables in PostgreSQL using infra/schema.py.

Usage (from project root): python scripts/init_db.py
Safe to rerun: SQLModel.metadata.create_all uses checkfirst=True.
"""
from pathlib import Path
import os
import sys

import psycopg
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from infra.schema import create_schema, get_engine

load_dotenv(ROOT / '.env')
REQUIRED = ('documents', 'feedback', 'audit_events', 'approvals', 'chat_messages')


def main():
    url = (os.getenv('POSTGRES_DATABASE_URL') or os.getenv('DATABASE_URL') or '').strip()
    if not url or 'YOUR_' in url or 'USERNAME:' in url:
        print('ERROR: Set a real POSTGRES_DATABASE_URL in the project .env file.')
        return 1
    print('Connecting to PostgreSQL (credentials hidden)...')
    try:
        engine = get_engine(url)
        try:
            create_schema(engine)
        finally:
            engine.dispose()
        with psycopg.connect(url, connect_timeout=15) as conn:
            with conn.cursor() as cur:
                cur.execute('SELECT current_database()')
                dbname = cur.fetchone()[0]
                cur.execute('SELECT to_regclass(%s)', ('public.chat_messages',))
                if cur.fetchone()[0] is None:
                    raise RuntimeError('chat_messages table was not created')
                for table in REQUIRED:
                    cur.execute('SELECT to_regclass(%s)', (f'public.{table}',))
                    if cur.fetchone()[0] is None:
                        raise RuntimeError(f'Missing table: {table}')
        print(f'SUCCESS: Database {dbname!r} initialized; verified {len(REQUIRED)} tables.')
        print('You can safely rerun this script. Existing rows are preserved.')
        return 0
    except Exception as exc:
        print(f'ERROR: Database initialization failed: {type(exc).__name__}: {exc}')
        return 1


if __name__ == '__main__':
    sys.exit(main())