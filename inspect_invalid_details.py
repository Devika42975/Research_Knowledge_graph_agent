"""Explain why extracted records fail ontology validation."""

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

from services.knowledge_validator import (  # noqa: E402
    get_canonical_name,
    load_ontology,
    normalize_relationship,
)


def inspect(paper_name: str) -> None:
    input_file = ROOT_DIR / "extracted_data" / f"{paper_name}_knowledge.json"
    if not input_file.exists():
        raise FileNotFoundError(f"Knowledge file not found: {input_file}")

    with input_file.open(encoding="utf-8") as file:
        data = json.load(file)

    ontology = load_ontology()
    valid_entity_types = {str(value).upper() for value in ontology["entity_types"]}
    valid_relationship_types = {str(value).upper() for value in ontology["relationship_types"]}
    rules = ontology.get("relationship_rules", {})
    entities_by_name = defaultdict(set)
    invalid_entities = []
    invalid_relationships = []

    for chunk in data.get("processed_chunks", []):
        for entity in chunk.get("entities", []):
            if not isinstance(entity, dict):
                invalid_entities.append((chunk, entity, "record is not an object"))
                continue
            name = entity.get("name")
            entity_type = str(entity.get("type", "")).strip().upper()
            if not isinstance(name, str) or not name.strip():
                invalid_entities.append((chunk, entity, "missing entity name"))
                continue
            if entity_type not in valid_entity_types:
                invalid_entities.append((chunk, entity, f"unknown entity type: {entity_type}"))
                continue
            entities_by_name[get_canonical_name(name)].add(entity_type)

    for chunk in data.get("processed_chunks", []):
        for relation in chunk.get("relationships", []):
            if not isinstance(relation, dict):
                invalid_relationships.append((chunk, relation, "record is not an object"))
                continue
            source = relation.get("source")
            target = relation.get("target")
            raw_relation = relation.get("relation")
            if not all(isinstance(value, str) and value.strip() for value in (source, target, raw_relation)):
                invalid_relationships.append((chunk, relation, "missing source, target, or relation"))
                continue

            source_name = get_canonical_name(source)
            target_name = get_canonical_name(target)
            relation_type = normalize_relationship(raw_relation, ontology)
            source_types = entities_by_name.get(source_name, set())
            target_types = entities_by_name.get(target_name, set())
            reason = None

            if relation_type not in valid_relationship_types:
                reason = f"unknown relationship type: {relation_type}"
            elif not source_types:
                reason = f"source entity not valid or not found: {source}"
            elif not target_types:
                reason = f"target entity not valid or not found: {target}"
            elif relation_type in rules:
                rule = rules[relation_type]
                valid_pair = any(
                    source_type in rule.get("source", []) and target_type in rule.get("target", [])
                    for source_type in source_types
                    for target_type in target_types
                )
                if not valid_pair:
                    reason = (
                        f"endpoint types not allowed: source={sorted(source_types)}, "
                        f"target={sorted(target_types)}, relation={relation_type}"
                    )
            if reason:
                invalid_relationships.append((chunk, relation, reason))

    print(f"Paper: {data.get('filename', paper_name)}")
    print(f"Invalid entities: {len(invalid_entities)}")
    print(f"Invalid relationships: {len(invalid_relationships)}")
    if invalid_entities:
        print("\nINVALID ENTITIES\n----------------")
        for chunk, entity, reason in invalid_entities:
            print(f"chunk={chunk.get('chunk_id')} page={chunk.get('page_number')} {entity!r} -> {reason}")
    if invalid_relationships:
        print("\nINVALID RELATIONSHIPS\n--------------------")
        for chunk, relation, reason in invalid_relationships:
            print(
                f"chunk={chunk.get('chunk_id')} page={chunk.get('page_number')} "
                f"{relation.get('source', '?')} --{relation.get('relation', '?')}--> "
                f"{relation.get('target', '?')} -> {reason}"
            )


if __name__ == "__main__":
    inspect(sys.argv[1] if len(sys.argv) > 1 else "research_paper")
