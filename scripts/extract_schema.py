# scripts/extract_schema.py
import json
from sqlalchemy import create_engine, inspect
from dotenv import load_dotenv
import os

load_dotenv()  # expects DATABASE_URL in .env

# Example DATABASE_URL for PostgreSQL: postgresql://user:pass@host:5432/dbname
DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise RuntimeError("Set DATABASE_URL in .env")

engine = create_engine(DATABASE_URL,
    connect_args={"options": "-csearch_path=ehub,public"})
inspector = inspect(engine)

schema = {}
for table_name in inspector.get_table_names(schema="ehub"):
    cols = inspector.get_columns(table_name, schema="ehub")
    schema[table_name] = {}
    for c in cols:
        # c has keys like 'name', 'type'
        schema[table_name][c['name']] = str(c.get('type'))

# optional: add short human-friendly descriptions (manually or auto-generated)
# e.g., schema['customers']['mobile_no_description'] = "Customer mobile phone number"

os.makedirs("../schema_cache", exist_ok=True)
with open("../schema_cache/schema.json", "w") as f:
    json.dump(schema, f, indent=2)

print("Wrote ../schema_cache/schema.json")
