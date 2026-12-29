import json
import re
from pathlib import Path
ROOT = Path(__file__).resolve().parent

with open(ROOT / "extracted_data/knowledge_graph_knowledge.json", encoding="utf-8") as f:
    data = json.load(f)

with open(ROOT / "config/research_ontology.json", encoding="utf-8") as f:
    ontology = json.load(f)


def normalize(name):
    name = name.strip().casefold()
    name = re.sub(r"\s+", " ", name)
    name = re.sub(r"[^\w\s-]", "", name)
    return name


aliases = {
    "cnn": "convolutional neural network",
    "convolution neural networks": "convolutional neural network",
    "convolutional neural networks": "convolutional neural network",
    "ml": "machine learning",
    "ai": "artificial intelligence",
    "dl": "deep learning"
}


def canonical(name):
    name = normalize(name)
    return aliases.get(name, name)


entities = set()

for chunk in data.get("processed_chunks", []):
    for entity in chunk.get("entities", []):
        if isinstance(entity, dict):
            name = entity.get("name")
            entity_type = entity.get("type")

            if isinstance(name, str) and isinstance(entity_type, str):
                if entity_type.upper() in ontology["entity_types"]:
                    entities.add((canonical(name), entity_type.upper()))


valid_relations = set(ontology["relationship_types"])
relation_aliases = ontology.get("relationship_aliases", {})
rules = ontology.get("relationship_rules", {})

print("\nINVALID RELATIONSHIPS")
print("--------------------")

count = 0

for chunk in data.get("processed_chunks", []):
    for relation in chunk.get("relationships", []):

        source = relation.get("source", "")
        target = relation.get("target", "")
        rel_type = relation.get("relation", "").strip().upper()

        rel_type = relation_aliases.get(rel_type, rel_type)

        source_name = canonical(source)
        target_name = canonical(target)

        source_keys = [e for e in entities if e[0] == source_name]
        target_keys = [e for e in entities if e[0] == target_name]

        reason = None

        if rel_type not in valid_relations:
            reason = "Unknown relationship type"

        elif not source_keys:
            reason = "Source entity not found"

        elif not target_keys:
            reason = "Target entity not found"

        elif rel_type in rules:
            rule = rules[rel_type]

            valid_pair = any(
                s[1] in rule["source"] and t[1] in rule["target"]
                for s in source_keys
                for t in target_keys
            )

            if not valid_pair:
                reason = "Source/target entity types not allowed"

        if reason:
            count += 1
            print(f"\nRelationship: {relation}")
            print("Reason:", reason)

print("\nTotal invalid relationships:", count)