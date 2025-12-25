# scripts/load_data.py
import csv
from typing import Dict

def load_label_schema(csv_path: str) -> Dict[str, Dict[str, str]]:
    schema = {}
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            l3_id = row["l3_id"].strip()
            schema[l3_id] = row
    return schema
