import os
import shutil
import json
from datetime import datetime
from google.cloud import storage
import cv2
import pandas as pd
from ultralytics import YOLO
import sqlite3

BASE_DIR = os.getcwd()
RAW_DIR = os.path.join(BASE_DIR, "images/raw")
PROCESSED_DIR = os.path.join(BASE_DIR, "images/processed")
MODEL_OUTPUT_DIR = os.path.join(BASE_DIR, "images/model_output")
MODEL_DIR = os.path.join(BASE_DIR, "model")
DB_DIR = os.path.join(BASE_DIR, "database")
JSON_DIR = os.path.join(DB_DIR, "json_logs")
EXCEL_DIR = os.path.join(DB_DIR, "excel")
MODEL_PATH = os.path.join(MODEL_DIR, "best.pt")
EXCEL_PATH = os.path.join(EXCEL_DIR, "egg_summary.xlsx")
DB_PATH = os.path.join(DB_DIR, "queue.db")
CONF_THRESHOLD = 0.1
BATCH_SIZE = 5
PROCESS_HOUR = 17
GCS_BUCKET = "cdews-app"
GCS_CAPTURED_FOLDER = "captured"
GCS_PROCESSED_FOLDER = "processed"
GCS_KEY_FILE = "your-key.json" #supressed 

for folder in [
    RAW_DIR,
    PROCESSED_DIR,
    MODEL_OUTPUT_DIR,
    MODEL_DIR,
    DB_DIR,
    JSON_DIR,
    EXCEL_DIR,
]:
    os.makedirs(folder, exist_ok=True)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Place your YOLO model 'best.pt' in {MODEL_DIR}")

model = YOLO(MODEL_PATH)

conn = sqlite3.connect(DB_PATH, check_same_thread=False)
cursor = conn.cursor()
cursor.execute(
    """
CREATE TABLE IF NOT EXISTS queue (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    device_id TEXT,
    image_path TEXT UNIQUE,
    processed INTEGER DEFAULT 0
)
"""
)
conn.commit()

os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = GCS_KEY_FILE
storage_client = storage.Client()
bucket = storage_client.bucket(GCS_BUCKET)


def save_json_result(data, filename):
    json_path = os.path.join(JSON_DIR, filename)
    with open(json_path, "w") as f:
        json.dump(data, f, indent=4)
    return json_path


def black_white_focus(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    _, bw = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY_INV)
    processed_path = os.path.join(PROCESSED_DIR, os.path.basename(image_path))
    cv2.imwrite(processed_path, bw)
    return processed_path


def draw_boxes(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return 0, ""
    results = model(image_path)[0]
    egg_count = 0
    for box in results.boxes:
        conf_val = float(box.conf[0])
        if conf_val < CONF_THRESHOLD:
            continue
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cls = int(box.cls[0])
        label_text = f"{model.names[cls]} ({conf_val*100:.1f}%)"
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(
            img,
            label_text,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
        )
        egg_count += 1
    annotated_path = os.path.join(
        MODEL_OUTPUT_DIR,
        os.path.basename(image_path).rsplit(".", 1)[0] + "_annotated.jpg",
    )
    cv2.imwrite(annotated_path, img)
    return egg_count, annotated_path


def detect_eggs(image_path):
    return draw_boxes(image_path)


def enqueue_images(device_id, image_list):
    for img_path in image_list:
        raw_path = os.path.join(RAW_DIR, os.path.basename(img_path))
        shutil.copy(img_path, raw_path)
        try:
            cursor.execute(
                "INSERT INTO queue (device_id, image_path) VALUES (?, ?)",
                (device_id, raw_path),
            )
        except sqlite3.IntegrityError:
            pass
    conn.commit()


def update_excel(device_id, egg_count, timestamp):
    if os.path.exists(EXCEL_PATH):
        df_existing = pd.read_excel(EXCEL_PATH)
    else:
        df_existing = pd.DataFrame(columns=["Device ID", "Egg_Count", "DATE/TIME"])
    df_new = pd.DataFrame(
        [{"Device ID": device_id, "Egg_Count": egg_count, "DATE/TIME": timestamp}]
    )
    df_final = pd.concat([df_existing, df_new], ignore_index=True)
    df_final.to_excel(EXCEL_PATH, index=False)


def fetch_images_from_gcs():
    blobs = bucket.list_blobs(prefix=GCS_CAPTURED_FOLDER)
    fetched_files = []
    for blob in blobs:
        filename = os.path.basename(blob.name)
        if not filename:
            continue
        local_path = os.path.join(RAW_DIR, filename)
        if not os.path.exists(local_path):
            blob.download_to_filename(local_path)
            fetched_files.append(local_path)
    return fetched_files


def move_to_processed_gcs(local_path):
    filename = os.path.basename(local_path)
    source_blob = bucket.blob(f"{GCS_CAPTURED_FOLDER}/{filename}")
    dest_blob = bucket.blob(f"{GCS_PROCESSED_FOLDER}/{filename}")
    dest_blob.rewrite(source_blob)
    source_blob.delete()


def process_queue(batch_size=BATCH_SIZE):
    cursor.execute(
        "SELECT id, device_id, image_path FROM queue WHERE processed=0 ORDER BY id LIMIT ?",
        (batch_size,),
    )
    rows = cursor.fetchall()
    if not rows:
        return
    for queue_id, device_id, img_path in rows:
        bw_path = black_white_focus(img_path)
        egg_count, annotated_path = detect_eggs(img_path)
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        json_filename = os.path.splitext(os.path.basename(img_path))[0] + "_result.json"
        save_json_result(
            {
                "timestamp": timestamp,
                "device_id": device_id,
                "egg_count": egg_count,
                "raw_image": img_path,
                "processed_image": bw_path,
                "model_output_image": annotated_path,
            },
            json_filename,
        )
        cursor.execute("UPDATE queue SET processed=1 WHERE id=?", (queue_id,))
        conn.commit()
        update_excel(device_id, egg_count, timestamp)
        move_to_processed_gcs(img_path)


def fetch_and_enqueue_new_images():
    files = fetch_images_from_gcs()
    if files:
        enqueue_images("GCS_DEVICE", files)


if __name__ == "__main__":
    fetch_and_enqueue_new_images()
    process_queue(batch_size=BATCH_SIZE)
