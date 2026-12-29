import json
from pathlib import Path

file_path = Path(__file__).resolve().parent / "extracted_data" / "Ontology_paper_knowledge.json"

with open(file_path, "r", encoding="utf-8") as f:
    data = json.load(f)

targets = {
    "Validation on larger and diverse corpora",
    "Limited dataset"
}

for chunk in data["processed_chunks"]:
    for entity in chunk.get("entities", []):
        if entity.get("name") in targets:
            print(entity)