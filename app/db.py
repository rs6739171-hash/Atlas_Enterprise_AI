import json
from contextlib import contextmanager
import psycopg
from psycopg.rows import dict_row
from app.config import settings

@contextmanager
def connection():
    url = settings().POSTGRES_DATABASE_URL
    if not url:
        raise RuntimeError("Database URL not found")
    with psycopg.connect(url,row_factory=dict_row,connect_timeout = 10) as conn:
        yield conn

def audit(conn,actor,tenent,action,detail):
    conn.execute('INSERT INTO audit_events (actor,tenant_id,action,detail) VALUES (%s,%s,%s,%s)',
    (actor,tenent,action,json.dumps(detail)))