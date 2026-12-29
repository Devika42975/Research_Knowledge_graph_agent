import json
import re
import sys
from pathlib import Path
from collections import defaultdict

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from services.ontology_evolution import evolve_ontology

ONTOLOGY_FILE = ROOT_DIR / "config" / "research_ontology.json"


def load_ontology():
    with open(ONTOLOGY_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def get_file_paths():
    paper_name = (
        sys.argv[1].strip()
        if len(sys.argv) > 1
        else input("Enter paper name (without extension): ").strip()
    )

    input_file = ROOT_DIR / "extracted_data" / f"{paper_name}_knowledge.json"
    output_file = ROOT_DIR / "extracted_data" / f"{paper_name}_normalized_knowledge.json"

    return input_file, output_file


def normalize_name(name):
    name = name.strip().casefold()
    name = re.sub(r"\s+", " ", name)
    name = re.sub(r"[^\w\s-]", "", name)
    return name


ENTITY_ALIASES = {
    "cnn": "convolutional neural network",
    "convolution neural networks": "convolutional neural network",
    "convolutional neural networks": "convolutional neural network",
    "ml": "machine learning",
    "ai": "artificial intelligence",
    "dl": "deep learning"
}


def get_canonical_name(name):
    normalized = normalize_name(name)
    return ENTITY_ALIASES.get(normalized, normalized)


def normalize_relationship(relation_type, ontology):
    relation_type = relation_type.strip().upper()

    aliases = ontology.get("relationship_aliases", {})

    return aliases.get(relation_type, relation_type)


def validate_and_normalize(data, ontology):

    valid_entity_types = set(ontology["entity_types"])
    valid_relationship_types = set(ontology["relationship_types"])
    relationship_rules = ontology.get("relationship_rules", {})

    entities = {}
    relationships = {}
    entity_occurrences = defaultdict(list)

    invalid_entities = 0
    invalid_relationships = 0
    unchecked_relationships = 0

    processed_chunks = data.get("processed_chunks", [])

    # PASS 1: Validate and collect entities.

    for chunk in processed_chunks:

        chunk_id = chunk.get("chunk_id")
        page_number = chunk.get("page_number")

        for entity in chunk.get("entities", []):

            if not isinstance(entity, dict):
                invalid_entities += 1
                continue

            name = entity.get("name")
            entity_type = entity.get("type")

            if not isinstance(name, str) or not name.strip():
                invalid_entities += 1
                continue

            if not isinstance(entity_type, str):
                invalid_entities += 1
                continue

            entity_type = entity_type.strip().upper()

            if entity_type not in valid_entity_types:
                invalid_entities += 1
                continue

            canonical_name = get_canonical_name(name)

            if not canonical_name:
                invalid_entities += 1
                continue

            entity_key = (canonical_name, entity_type)

            if entity_key not in entities:
                entities[entity_key] = {
                    "name": canonical_name,
                    "type": entity_type,
                    "description": entity.get("description", ""),
                    "aliases": set(),
                    "sources": []
                }

            entities[entity_key]["aliases"].add(name.strip())

            entity_occurrences[entity_key].append({
                "chunk_id": chunk_id,
                "page_number": page_number
            })

    # PASS 2: Validate relationships using ontology rules.

    for chunk in processed_chunks:

        chunk_id = chunk.get("chunk_id")
        page_number = chunk.get("page_number")

        for relation in chunk.get("relationships", []):

            if not isinstance(relation, dict):
                invalid_relationships += 1
                continue

            source = relation.get("source")
            target = relation.get("target")
            relation_type = relation.get("relation")

            if not all(
                isinstance(value, str) and value.strip()
                for value in (source, target, relation_type)
            ):
                invalid_relationships += 1
                continue

            source_name = get_canonical_name(source)
            target_name = get_canonical_name(target)

            relation_type = normalize_relationship(
                relation_type, ontology
            )

            # Check whether the relationship exists in the ontology.

            if relation_type not in valid_relationship_types:
                invalid_relationships += 1
                continue

            source_keys = [
                key for key in entities if key[0] == source_name
            ]

            target_keys = [
                key for key in entities if key[0] == target_name
            ]

            if not source_keys or not target_keys:
                invalid_relationships += 1
                continue

            # Check allowed source and target entity types.

            rule = relationship_rules.get(relation_type)

            if rule:
                allowed_sources = set(rule["source"])
                allowed_targets = set(rule["target"])

                valid_pairs = [
                    (source_key, target_key)
                    for source_key in source_keys
                    for target_key in target_keys
                    if source_key[1] in allowed_sources
                    and target_key[1] in allowed_targets
                ]

                if not valid_pairs:
                    invalid_relationships += 1
                    continue

            else:
                # Relationship is known, but its type constraints
                # have not yet been defined in the ontology.

                unchecked_relationships += 1

                valid_pairs = [
                    (source_key, target_key)
                    for source_key in source_keys
                    for target_key in target_keys
                ]

            # Store valid relationships.

            for source_key, target_key in valid_pairs:

                relation_key = (
                    source_key,
                    relation_type,
                    target_key
                )

                if relation_key not in relationships:
                    relationships[relation_key] = {
                        "source": source_key[0],
                        "source_type": source_key[1],
                        "relation": relation_type,
                        "target": target_key[0],
                        "target_type": target_key[1],
                        "description": relation.get("description", ""),
                        "sources": []
                    }

                source_reference = {
                    "chunk_id": chunk_id,
                    "page_number": page_number
                }

                if source_reference not in relationships[relation_key]["sources"]:
                    relationships[relation_key]["sources"].append(
                        source_reference
                    )

    # PASS 3: Prepare final normalized entities.

    normalized_entities = []

    for key, entity in entities.items():

        entity["aliases"] = sorted(entity["aliases"])
        entity["sources"] = entity_occurrences[key]

        normalized_entities.append(entity)

    normalized_relationships = list(relationships.values())

    # PASS 4: Return normalized knowledge and validation summary.

    return {
        "filename": data.get("filename"),
        "total_chunks": data.get("total_chunks"),
        "processed_chunks": len(processed_chunks),
        "entities": normalized_entities,
        "relationships": normalized_relationships,
        "validation_summary": {
            "total_entities": sum(
                len(chunk.get("entities", []))
                for chunk in processed_chunks
            ),
            "unique_entities": len(normalized_entities),
            "total_relationships": sum(
                len(chunk.get("relationships", []))
                for chunk in processed_chunks
            ),
            "unique_relationships": len(normalized_relationships),
            "invalid_entities": invalid_entities,
            "invalid_relationships": invalid_relationships,
            "unchecked_relationships": unchecked_relationships,
            "ontology_evolution": data.get("ontology_evolution", {})
        }
    }


def main():

    INPUT_FILE, OUTPUT_FILE = get_file_paths()

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Knowledge extraction file not found: {INPUT_FILE}"
        )

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        data = json.load(file)

    ontology = load_ontology()
    evolution = evolve_ontology(data, ontology)
    data["ontology_evolution"] = evolution

    print("\nStarting ontology-based knowledge validation...")
    print("Research paper:", data.get("filename"))

    result = validate_and_normalize(data, ontology)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=4, ensure_ascii=False)

    summary = result["validation_summary"]

    print("\nKnowledge validation completed!")
    print("--------------------------------")
    print("Processed chunks:", result["processed_chunks"])
    print("Total entities:", summary["total_entities"])
    print("Unique entities:", summary["unique_entities"])
    print("Total relationships:", summary["total_relationships"])
    print("Unique relationships:", summary["unique_relationships"])
    print("Invalid entities:", summary["invalid_entities"])
    print("Invalid relationships:", summary["invalid_relationships"])
    print("Unchecked relationships:", summary["unchecked_relationships"])
    print("Ontology evolution:", evolution["status"])
    print("New relationship types:", evolution["new_relationship_types"])
    print("\nSaved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
