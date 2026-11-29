"""
perbaiki_data_uji.py
====================
Menandai ulang kolom fact_sentimen.data_uji supaya SAMA PERSIS dengan data uji
pada 08_tfidf_training.py (train_test_split test_size=0.20, stratify, random_state=42),
dan SAMA untuk kedua model (Complement NB dan SVM).

Letakkan file ini di folder `pipeline` (satu folder dengan *_7_pelabelan.csv dan model_*.joblib).

CARA PAKAI (PowerShell, dari folder pipeline):
    $env:DATABASE_URL = "postgresql://...neon.tech/neondb?sslmode=require"

    python perbaiki_data_uji.py              -> MODE CEK: hanya membaca & menampilkan hasil, TIDAK mengubah database
    python perbaiki_data_uji.py --jalankan   -> MODE JALANKAN: backup dulu, lalu mengubah data_uji di database

Untuk MENGEMBALIKAN ke kondisi sebelum dijalankan (pakai tabel backup):
    UPDATE fact_sentimen f SET data_uji = b.data_uji
    FROM backup_data_uji b WHERE b.id_fact = f.id_fact;
"""
import os
import sys

import numpy as np
import pandas as pd
import psycopg2
from sklearn.model_selection import train_test_split

JALANKAN = "--jalankan" in sys.argv

APPS = [("instagram", 1), ("tiktok", 2), ("x", 3)]   # sama seperti update_db_dari_pipeline.py
NB_MODEL_ID, SVM_MODEL_ID = 1, 2                      # sama seperti update_db_dari_pipeline.py
LABEL_TO_ID = {"Positif": 1, "Negatif": 2, "Netral": 3}
ID_TO_LABEL = {v: k for k, v in LABEL_TO_ID.items()}


def hitung_metrik(aktual, prediksi):
    """aktual & prediksi = list label 'Positif'/'Negatif'."""
    a = np.array(aktual); p = np.array(prediksi)
    tp = int(((a == "Positif") & (p == "Positif")).sum())
    fn = int(((a == "Positif") & (p == "Negatif")).sum())
    fp = int(((a == "Negatif") & (p == "Positif")).sum())
    tn = int(((a == "Negatif") & (p == "Negatif")).sum())
    tot = tp + fn + fp + tn
    acc = (tp + tn) / tot if tot else 0
    prec = tp / (tp + fp) if (tp + fp) else 0
    rec = tp / (tp + fn) if (tp + fn) else 0
    f1p = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
    pn = tn / (tn + fn) if (tn + fn) else 0
    rn = tn / (tn + fp) if (tn + fp) else 0
    f1n = 2 * pn * rn / (pn + rn) if (pn + rn) else 0
    return dict(total=tot, TP=tp, FN=fn, FP=fp, TN=tn, accuracy=acc, precision=prec,
                recall=rec, f1=f1p, macro_f1=(f1p + f1n) / 2)


def data_uji_pipeline(app_name, id_mulai):
    """Ulangi persis langkah update_db_dari_pipeline.py (id_ulasan) dan 08_tfidf_training.py (split)."""
    berkas = f"{app_name}_7_pelabelan.csv"
    df = pd.read_csv(berkas, keep_default_na=False)

    # --- urutan baris persis seperti update_db_dari_pipeline.py -> menentukan id_ulasan ---
    df_db = df[df["clean_text"].astype(str).str.len() > 0].reset_index(drop=True)
    df_db["id_ulasan"] = id_mulai + df_db.index

    # --- persis seperti muat_data() di 08_tfidf_training.py ---
    df_08 = df_db[df_db["label"].astype(str).str.strip().str.title().isin(["Positif", "Negatif"])]
    df_08 = df_08[df_08["clean_text"].astype(str).str.len() > 0]
    y = df_08["label"].astype(str).str.strip().str.title().tolist()

    # train_test_split pada nomor urut baris -> pembagian SAMA PERSIS dengan 08 (n, y, random_state sama)
    urutan = np.arange(len(df_08))
    _, idx_uji, _, y_uji = train_test_split(urutan, y, test_size=0.20, stratify=y, random_state=42)

    id_uji = df_08["id_ulasan"].to_numpy()[idx_uji]
    return df_db, df_08, [int(i) for i in id_uji], list(y_uji), id_mulai + len(df_db)


def main():
    url = os.environ.get("DATABASE_URL")
    if not url:
        print("ERROR: set dulu DATABASE_URL, contoh:")
        print('  $env:DATABASE_URL = "postgresql://...neon.tech/neondb?sslmode=require"')
        sys.exit(1)

    conn = psycopg2.connect(url, sslmode="require")
    conn.autocommit = False
    cur = conn.cursor()
    print("MODE:", "JALANKAN (database AKAN diubah)" if JALANKAN else "CEK (database TIDAK diubah)")

    # Pastikan id model sesuai
    cur.execute("SELECT id_model, nama_model FROM dim_model ORDER BY id_model")
    print("dim_model:", cur.fetchall())

    semua_id_uji = []
    id_mulai = 1
    aman = True
    for app_name, app_id in APPS:
        print(f"\n================ {app_name.upper()} (id_aplikasi={app_id}) ================")
        df_db, df_08, id_uji, y_uji, id_mulai_berikut = data_uji_pipeline(app_name, id_mulai)
        print(f"Baris di CSV (masuk DB) : {len(df_db):,}")
        print(f"Baris dipakai 08        : {len(df_08):,}")
        print(f"Data uji asli (20%)     : {len(id_uji):,}")

        # 1) Cek rentang id_ulasan di DB cocok
        cur.execute("""SELECT MIN(id_ulasan), MAX(id_ulasan), COUNT(DISTINCT id_ulasan)
                       FROM fact_sentimen WHERE id_aplikasi = %s AND id_ulasan BETWEEN %s AND %s""",
                    (app_id, id_mulai, id_mulai_berikut - 1))
        mn, mx, n = cur.fetchone()
        print(f"id_ulasan di DB         : {mn}..{mx} ({n:,} ulasan), harapan {id_mulai}..{id_mulai_berikut - 1}")
        if n != len(df_db):
            print("  !! JUMLAH TIDAK COCOK dengan CSV. Hentikan, kirim output ini.")
            aman = False

        # 2) Cek isi teks contoh cocok (10 baris acak)
        contoh = df_db.sample(min(10, len(df_db)), random_state=1)
        cocok = 0
        for _, r in contoh.iterrows():
            cur.execute("SELECT content FROM ulasan WHERE id_ulasan = %s", (int(r["id_ulasan"]),))
            hasil = cur.fetchone()
            if hasil and hasil[0] == str(r.get("content", ""))[:1000]:
                cocok += 1
        print(f"Cek teks ulasan cocok   : {cocok}/{len(contoh)}")
        if cocok < len(contoh):
            print("  !! Teks tidak cocok. Hentikan, kirim output ini.")
            aman = False

        # 3) Ambil label & prediksi dari DB untuk data uji asli, hitung metrik baru
        cur.execute("""SELECT id_ulasan, id_model, id_sentimen, id_sentimen_prediksi, data_uji
                       FROM fact_sentimen WHERE id_ulasan = ANY(%s)""", (id_uji,))
        df_f = pd.DataFrame(cur.fetchall(), columns=["id_ulasan", "id_model", "akt", "pred", "uji_lama"])
        label_csv = dict(zip(id_uji, y_uji))
        beda_label = int((df_f["akt"].map(ID_TO_LABEL) != df_f["id_ulasan"].map(label_csv)).sum())
        print(f"Label DB beda dg CSV    : {beda_label} baris")
        for nama, mid in [("Complement NB", NB_MODEL_ID), ("SVM", SVM_MODEL_ID)]:
            s = df_f[df_f["id_model"] == mid]
            m = hitung_metrik(s["akt"].map(ID_TO_LABEL), s["pred"].map(ID_TO_LABEL))
            print(f"  [{nama:13s}] total={m['total']:,}  TP={m['TP']:,} FN={m['FN']:,} FP={m['FP']:,} TN={m['TN']:,}")
            print(f"  {'':15s} acc={m['accuracy']:.4f} prec={m['precision']:.4f} rec={m['recall']:.4f} "
                  f"F1={m['f1']:.4f} macroF1={m['macro_f1']:.4f}")
            print(f"  {'':15s} (sebelumnya ditandai data_uji: {int(s['uji_lama'].sum()):,} dari {len(s):,})")

        semua_id_uji.extend(id_uji)
        id_mulai = id_mulai_berikut

    print(f"\nTotal data uji asli semua aplikasi: {len(semua_id_uji):,} ulasan "
          f"(= {2 * len(semua_id_uji):,} baris fakta untuk 2 model)")

    if not JALANKAN:
        print("\nMODE CEK selesai. Database TIDAK diubah. Kirim seluruh output ini untuk dicek.")
        conn.close(); return
    if not aman:
        print("\nDIBATALKAN: ada pengecekan yang tidak cocok. Database TIDAK diubah.")
        conn.close(); return

    # ---- Backup kolom data_uji lama ----
    cur.execute("SELECT to_regclass('public.backup_data_uji')")
    if cur.fetchone()[0] is None:
        cur.execute("CREATE TABLE backup_data_uji AS SELECT id_fact, data_uji FROM fact_sentimen")
        print("\nBackup dibuat: tabel backup_data_uji")
    else:
        print("\nTabel backup_data_uji sudah ada (backup lama dipertahankan)")

    # ---- Tandai ulang ----
    cur.execute("UPDATE fact_sentimen SET data_uji = FALSE WHERE data_uji = TRUE")
    print(f"Reset data_uji -> FALSE : {cur.rowcount:,} baris")
    cur.execute("UPDATE fact_sentimen SET data_uji = TRUE WHERE id_ulasan = ANY(%s) AND id_model IN (%s, %s)",
                (semua_id_uji, NB_MODEL_ID, SVM_MODEL_ID))
    print(f"Set data_uji -> TRUE    : {cur.rowcount:,} baris")
    conn.commit()
    print("COMMIT berhasil. Buka dashboard -> Admin -> Bersihkan cache.")
    conn.close()


if __name__ == "__main__":
    main()
