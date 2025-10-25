import os
import json
import re
from sentence_transformers import SentenceTransformer
import chromadb
from gpt4all import GPT4All
import sqlglot
from sqlalchemy import create_engine, text
from dotenv import load_dotenv
from transformers import AutoTokenizer

load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise RuntimeError("Set DATABASE_URL in .env")

tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")

# --- Chroma setup ---
client = chromadb.PersistentClient(path="../chroma_db")
collection_name = "db_schema_columns"
collections = [c.name for c in client.list_collections()]
collection = client.get_collection(name=collection_name) if collection_name in collections else client.create_collection(name=collection_name)

embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# --- LLM ---
llm = GPT4All("Phi-3-mini-4k-instruct-q4.gguf", model_path="../models")

# --- DB engine ---
engine = create_engine(DATABASE_URL)

# --- Retrieve relevant columns ---
def retrieve_relevant_columns(query, top_k=4):
    q_emb = embed_model.encode([query])[0].tolist()
    results = collection.query(
        query_embeddings=[q_emb],
        n_results=top_k,
        include=["metadatas", "documents"]
    )
    metadatas = results["metadatas"][0]
    context = {}
    for md in metadatas:
        table = md.get("table")
        column = md.get("column")
        if table and column:
            context.setdefault(table, []).append(column)
    return context

# --- Prompt ---
PROMPT_TEMPLATE = """
You are a PostgreSQL SQL expert.
Generate a single, valid SELECT statement based strictly on the schema below.
Do NOT use joins or aliases. Only use one table per query.
Generate exactly **one SQL SELECT statement** only. Do NOT generate multiple queries. Do NOT use joins or subqueries. Only use one table from the schema.
Use only the table names exactly as listed in the schema JSON.
Do not modify, prefix, or pluralize any table names.

Schema:
{schema_context}

Rules:
1. Only use the tables and columns listed above.
2. Do not invent columns or use aliases like t.*.
3. Add LIMIT 100 if many rows might return.
4. Return ONLY the SQL, no explanations or markdown.

Question:
{question}
"""

def build_schema_context_text(schema_context):
    return "\n".join(f"{t}({', '.join(cols)})" for t, cols in schema_context.items())

# --- SQL utilities ---
def remove_sql_comments(sql_text):
    sql_text = re.sub(r"--.*", "", sql_text)
    sql_text = re.sub(r"/\*.*?\*/", "", sql_text, flags=re.DOTALL)
    return sql_text.strip()

def extract_sql_from_llm(raw_text):
    sql = raw_text.strip()
    sql = re.sub(r"^```sql\s*|^```|```$", "", sql, flags=re.IGNORECASE).strip()
    sql = re.sub(r"^-+\s*response\s*:\s*", "", sql, flags=re.IGNORECASE).strip()
    match = re.search(r"(select\s.+)", sql, flags=re.IGNORECASE | re.DOTALL)
    return match.group(1).strip().rstrip(";") if match else sql

def is_safe_sql(sql_text):
    sql_text = remove_sql_comments(sql_text).strip().lower()
    if not sql_text.startswith("select"):
        return False
    forbidden = ["insert", "update", "delete", "drop", "alter", "create"]
    if any(f in sql_text for f in forbidden):
        return False
    try:
        sqlglot.parse_one(sql_text, read="postgres")
    except Exception:
        return False
    return True

def verify_columns_exist(sql_text, allowed_schema):
    try:
        ast = sqlglot.parse_one(sql_text, read="postgres")
    except Exception:
        return False, "SQL parse error"

    for col in ast.find_all(sqlglot.exp.Column):
        col_name = col.name
        table = col.table
        if col_name == "*":
            continue
        if table and table not in allowed_schema:
            return False, f"Unknown table {table}"
        if table and col_name not in allowed_schema.get(table, []):
            return False, f"Unknown column {table}.{col_name}"
        if not table:
            found = any(col_name in cols for cols in allowed_schema.values())
            if not found:
                return False, f"Unknown column {col_name}"
    return True, "ok"

def count_tokens(text):
    return len(tokenizer.encode(text))

def extract_first_select(sql_text):
    matches = re.findall(r"(select\s.+?;)", sql_text, flags=re.IGNORECASE | re.DOTALL)
    if matches:
        return matches[0].rstrip(";")
    # fallback
    match = re.search(r"(select\s.+)", sql_text, flags=re.IGNORECASE | re.DOTALL)
    return match.group(1).strip().rstrip(";") if match else sql_text

def normalize_table_names(sql_text, allowed_schema):
    # Replace any table name in SQL with the closest match from allowed_schema
    for table in allowed_schema.keys():
        pattern = re.compile(rf"\b{table}\b", flags=re.IGNORECASE)
        sql_text = pattern.sub(table, sql_text)
    return sql_text

# --- Main pipeline ---
def answer_question(question):
    schema_context = retrieve_relevant_columns(question, top_k=20)
    schema_text = build_schema_context_text(schema_context)
    prompt = PROMPT_TEMPLATE.format(schema_context=schema_text, question=question)

    # Trim schema if prompt too big
    while count_tokens(prompt) > 1800 and len(schema_context) > 1:
        schema_context = dict(list(schema_context.items())[:len(schema_context)//2])
        schema_text = build_schema_context_text(schema_context)
        prompt = PROMPT_TEMPLATE.format(schema_context=schema_text, question=question)

    raw_sql = llm.generate(prompt=prompt, max_tokens=256, temp=0.1)
    sql = extract_sql_from_llm(raw_sql)

    # extract first select
    sql = extract_first_select(sql)

    print("LLM generated SQL:\n", sql)

    if not is_safe_sql(sql):
        return {"error": "Generated SQL failed safety checks."}

    with open("../schema_cache/schema.json") as f:
        full_schema = json.load(f)

    # check table names
    sql = normalize_table_names(sql, full_schema)

    ok, msg = verify_columns_exist(sql, full_schema)
    if not ok:
        return {"error": f"Column verification failed: {msg}"}

    try:
        with engine.connect() as conn:
            result = conn.execute(text(sql))
            rows = result.fetchall()  # fetch once
            print(rows)
            rows = [dict(r._mapping) for r in rows]  # convert to dict safely
            return {"sql": sql, "rows": rows}
    except Exception as e:
        return {"error": f"DB execution error: {str(e)}"}

# --- CLI ---
if __name__ == "__main__":
    while True:
        q = input("\nAsk (or 'exit'): ")
        if q.strip().lower() in ("exit", "quit"):
            break
        out = answer_question(q)
        print(json.dumps(out, indent=2, default=str))
