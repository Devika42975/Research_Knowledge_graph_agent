import json
import time
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from google import genai
from config.config import settings

EXTRACTED_DIR = ROOT_DIR / "extracted_data"

client = genai.Client(api_key=settings.GEMINI_API_KEY)

MAX_GEMINI_RETRIES = 3


def _generate_json(prompt):
    last_error = None

    for attempt in range(MAX_GEMINI_RETRIES):
        try:
            response = client.models.generate_content(
                model=settings.GEMINI_MODEL,
                contents=prompt,
                config={"response_mime_type": "application/json"}
            )

            if not response.text:
                raise ValueError("Gemini returned an empty response.")

            text = response.text.strip()

            if text.startswith("```"):
                text = text.removeprefix("```json").removeprefix("```")
                text = text.removesuffix("```").strip()

            parsed = json.loads(text)

            if not isinstance(parsed, dict):
                raise ValueError("Gemini response must be a JSON object.")

            return parsed

        except (json.JSONDecodeError, ValueError) as error:
            last_error = error
        except Exception as error:
            last_error = error

        if attempt + 1 < MAX_GEMINI_RETRIES:
            time.sleep(2 ** attempt)

    raise RuntimeError(
        f"Gemini extraction failed after {MAX_GEMINI_RETRIES} attempts: {last_error}"
    ) from last_error


def extract_knowledge(chunk):

    prompt = f"""
You are an expert research paper analysis assistant.

Analyze the following research paper text.

Prefer these existing entity types when they accurately describe the text:
- RESEARCH_PROBLEM
- METHOD
- ALGORITHM
- DATASET
- METRIC
- RESULT
- LIMITATION
- FUTURE_WORK

Important ontology-evolution rule:
- You may output a new candidate entity type when none of the existing types is
  semantically correct. Use a concise uppercase name such as MODEL_COMPONENT.
- You may output a new candidate relationship when none of the usual research
  relationships is semantically correct. Use a concise uppercase name such as
  BACKBONE_OF.
- Do not invent new types when an existing type is suitable. The validator will
  ask Gemini to map or approve genuinely new candidates later.

Return ONLY valid JSON in this structure:

{{
    "entities": [
        {{
            "name": "Entity name",
            "type": "ENTITY_TYPE",
            "description": "Short explanation"
        }}
    ],
    "relationships": [
        {{
            "source": "Source entity name",
            "relation": "RELATION_TYPE",
            "target": "Target entity name",
            "description": "Explanation"
        }}
    ]
}}

Rules:
1. Extract only information supported by the text.
2. Never invent results or relationships.
3. Every relationship must refer to extracted entities.
4. Use consistent entity names.
5. Return empty arrays if nothing is found.

Research paper text:

{chunk["text"]}
"""

    extracted = _generate_json(prompt)

    entities = extracted.get("entities", [])
    relationships = extracted.get("relationships", [])

    if not isinstance(entities, list) or not isinstance(relationships, list):
        raise ValueError("Invalid JSON structure.")

    valid_entities = []

    for entity in entities:
        if not isinstance(entity, dict):
            continue

        if all(
            isinstance(entity.get(field), str) and entity[field].strip()
            for field in ("name", "type")
        ):
            valid_entities.append(entity)

    entity_names = {
        entity["name"].casefold() for entity in valid_entities
    }

    valid_relationships = []

    for relation in relationships:
        if not isinstance(relation, dict):
            continue

        source = relation.get("source")
        target = relation.get("target")
        relation_type = relation.get("relation")

        if (
            isinstance(source, str)
            and isinstance(target, str)
            and isinstance(relation_type, str)
            and source.casefold() in entity_names
            and target.casefold() in entity_names
        ):
            valid_relationships.append(relation)

    return {
        "chunk_id": chunk["chunk_id"],
        "page_number": chunk["page_number"],
        "entities": valid_entities,
        "relationships": valid_relationships
    }


def main():

    # Get paper name dynamically
    paper_name = (
        sys.argv[1].strip()
        if len(sys.argv) > 1
        else input("Enter paper name (without extension): ").strip()
    )

    if paper_name.endswith(".json"):
        paper_name = paper_name[:-5]

    if not paper_name or Path(paper_name).name != paper_name:
        print("Invalid paper name.")
        return

    # Dynamic input and output paths
    input_file = EXTRACTED_DIR / f"{paper_name}.json"
    output_file = EXTRACTED_DIR / f"{paper_name}_knowledge.json"

    if not input_file.exists():
        print("Input file not found:", input_file)
        return

    with open(input_file, "r", encoding="utf-8") as file:
        paper_data = json.load(file)

    chunks = paper_data.get("chunks", [])

    if not chunks:
        raise ValueError("No chunks found.")

    # Load previous progress if available
    if output_file.exists():

        with open(output_file, "r", encoding="utf-8") as file:
            output_data = json.load(file)

        if output_data.get("filename") != paper_data["filename"]:
            raise ValueError("Output file belongs to a different paper.")

    else:

        output_data = {
            "filename": paper_data["filename"],
            "total_chunks": len(chunks),
            "processed_chunks": []
        }

    completed_ids = {
        item["chunk_id"]
        for item in output_data["processed_chunks"]
    }

    pending_chunks = [
        chunk for chunk in chunks
        if chunk["chunk_id"] not in completed_ids
    ]

    print("\nResearch paper:", paper_data["filename"])
    print("Total chunks:", len(chunks))
    print("Already processed:", len(completed_ids))
    print("Remaining chunks:", len(pending_chunks))

    # Process all remaining chunks
    for chunk in pending_chunks:

        print(f"\nProcessing chunk {chunk['chunk_id']}...")

        try:
            result = extract_knowledge(chunk)

            output_data["processed_chunks"].append(result)

            # Save progress after every chunk
            with open(output_file, "w", encoding="utf-8") as file:
                json.dump(
                    output_data,
                    file,
                    indent=4,
                    ensure_ascii=False
                )

            print("Entities:", len(result["entities"]))
            print("Relationships:", len(result["relationships"]))

            completed = len(output_data["processed_chunks"])
            print(f"Progress: {completed}/{len(chunks)}")

            time.sleep(2)

        except Exception as error:
            print("Error:", error)
            print("Stopping. Progress has been saved.")
            break

    print("\nKnowledge extraction finished.")
    print(
        f"Processed: {len(output_data['processed_chunks'])}/{len(chunks)}"
    )
    print("Output:", output_file)


if __name__ == "__main__":
    main()
