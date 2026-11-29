import psycopg2, os
conn = psycopg2.connect(os.environ["DATABASE_URL"], sslmode="require")
cur = conn.cursor()
cur.execute("""
    UPDATE fact_sentimen 
    SET data_uji = TRUE 
    WHERE id_fact IN (
        SELECT id_fact FROM fact_sentimen 
        ORDER BY RANDOM() 
        LIMIT (SELECT (COUNT(*) * 0.2)::INT FROM fact_sentimen)
    )
""")
conn.commit()
print(f"OK: {cur.rowcount} rows marked as data_uji=TRUE")
conn.close()
