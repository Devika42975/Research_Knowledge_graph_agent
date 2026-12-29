import json
import time
import os
import sys
import re
from pathlib import Path

# Set project root path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

# Load environment variables
from dotenv import load_dotenv
load_dotenv(ROOT_DIR / ".env", override=True)

from config.config import settings
from google import genai
from neo4j import GraphDatabase


# Initialize Gemini
client = genai.Client(api_key=settings.GEMINI_API_KEY)

# Initialize Neo4j
driver = GraphDatabase.driver(
    os.getenv("NEO4J_URI"),
    auth=(
        os.getenv("NEO4J_USERNAME"),
        os.getenv("NEO4J_PASSWORD")
    )
)

DATABASE = os.getenv("NEO4J_DATABASE")

CHUNK_FILE = ROOT_DIR / "extracted_data" / "research_paper.json"


def load_chunks():

    with open(CHUNK_FILE, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data["filename"], data["chunks"]


def retrieve_relevant_chunks(question, chunks, top_k=5):

    stop_words = {
        "what", "is", "are", "the", "a", "an",
        "of", "in", "on", "and", "to", "for",
        "how", "does", "do", "which", "was",
        "were", "this", "that", "with"
    }

    def tokenize(text):
        words = re.findall(r"[a-zA-Z0-9-]+", text.lower())
        return set(words) - stop_words

    question_words = tokenize(question)

    scored_chunks = []

    for chunk in chunks:

        text_words = tokenize(chunk["text"])

        score = len(question_words.intersection(text_words))

        if score > 0:
            scored_chunks.append((score, chunk))

    scored_chunks.sort(
        key=lambda item: item[0],
        reverse=True
    )

    return [
        chunk for score, chunk in scored_chunks[:top_k]
    ]


def retrieve_graph_context(chunks):

    combined_text = " ".join(
        chunk["text"] for chunk in chunks
    ).lower()

    with driver.session(database=DATABASE) as session:

        result = session.run("""
            MATCH (e:Entity)
            WHERE $text CONTAINS toLower(e.name)

            OPTIONAL MATCH (e)-[r:RELATED_TO]-(other:Entity)

            RETURN e.name AS entity,
                   e.type AS entity_type,
                   e.description AS description,
                   collect(DISTINCT {
                       related_entity: other.name,
                       relation: r.relation
                   }) AS relationships

            LIMIT 30
        """, text=combined_text)

        return [record.data() for record in result]


def generate_answer(question, filename, chunks, graph_context):

    evidence = []

    for chunk in chunks:

        evidence.append({
            "paper": filename,
            "page": chunk["page_number"],
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"]
        })

    prompt = f"""
You are an intelligent research paper question-answering assistant.

Answer the user's question using ONLY the supplied research evidence.

USER QUESTION:
{question}

RESEARCH GRAPH CONTEXT:
{json.dumps(graph_context, indent=2)}

RESEARCH PAPER EVIDENCE:
{json.dumps(evidence, indent=2)}

Instructions:

1. Give a clear and understandable answer.
2. Use only facts supported by the supplied evidence.
3. Do not invent information.
4. Include paper name and page numbers for supporting evidence.
5. If the evidence is insufficient, clearly say so.
6. Use graph relationships when they help explain the answer.

Return the answer in this format:

ANSWER:
[Your answer]

EVIDENCE:
[Supporting information]

SOURCES:
[Paper name and page numbers]
"""

    # Gemini API call with automatic retries
    for attempt in range(3):

        try:

            response = client.models.generate_content(
                model=settings.GEMINI_MODEL,
                contents=prompt
            )

            break

        except Exception as e:

            error_message = str(e)

            if (
                "503" in error_message
                or "UNAVAILABLE" in error_message
                or "429" in error_message
            ):

                if attempt < 2:

                    wait_time = 2 ** (attempt + 1)

                    print(
                        f"Gemini temporarily unavailable. "
                        f"Retrying in {wait_time} seconds..."
                    )

                    time.sleep(wait_time)

                else:
                    raise

            else:
                raise

    if not response.text:
        raise ValueError("Gemini returned an empty response.")

    return response.text


def ask_question(question):

    filename, chunks = load_chunks()

    relevant_chunks = retrieve_relevant_chunks(
        question,
        chunks
    )

    if not relevant_chunks:
        return "No relevant evidence was found in the research paper."

    graph_context = retrieve_graph_context(
        relevant_chunks
    )

    answer = generate_answer(
        question,
        filename,
        relevant_chunks,
        graph_context
    )

    return answer


if __name__ == "__main__":

    try:

        driver.verify_connectivity()

        print("\nResearch Knowledge Graph Question Answering")
        print("--------------------------------------------")

        while True:

            question = input(
                "\nAsk your research question (type exit to quit): "
            )

            if question.lower().strip() == "exit":
                break

            if not question.strip():
                continue

            print("\nGenerating answer...\n")

            answer = ask_question(question)

            print(answer)

    except Exception as error:

        print("Error:", error)

    finally:

        driver.close()