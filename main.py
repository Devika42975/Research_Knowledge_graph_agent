import sys
import subprocess
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT_DIR))

from services.pdf_process import (
    extract_pdf,
    save_extracted_data,
    UPLOAD_DIR,
    OUTPUT_DIR
)


def run_script(script_path, paper_name):

    result = subprocess.run(
        [sys.executable, str(script_path), paper_name],
        text=True,
        cwd=ROOT_DIR
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"Pipeline failed while running {script_path.name}"
        )


def main():

    print("\n===================================")
    print(" RESEARCH KNOWLEDGE GRAPH AGENT")
    print("===================================")

    # STEP 1: Select PDF
    pdf_files = sorted(UPLOAD_DIR.glob("*.pdf"))

    if not pdf_files:
        print("No PDF files found in uploads folder.")
        return

    print("\nAvailable research papers:\n")

    for index, pdf in enumerate(pdf_files, start=1):
        print(f"{index}. {pdf.name}")

    try:
        choice = int(input("\nSelect PDF number: "))

        if choice < 1 or choice > len(pdf_files):
            raise ValueError("Invalid selection.")

        selected_pdf = pdf_files[choice - 1]
        paper_name = selected_pdf.stem

        print("\nSelected:", selected_pdf.name)

        # STEP 2: PDF Processing
        print("\n[1/4] Extracting PDF text...")

        extracted_data = extract_pdf(selected_pdf)

        output_file = OUTPUT_DIR / f"{paper_name}.json"

        save_extracted_data(extracted_data, output_file)

        print("PDF extraction completed.")

        # STEP 3: Knowledge Extraction
        print("\n[2/4] Extracting research knowledge...")

        run_script(
            ROOT_DIR / "services" / "knowledge_extractor.py",
            paper_name
        )

        # STEP 4: Knowledge Validation
        print("\n[3/4] Validating research knowledge...")

        run_script(
            ROOT_DIR / "services" / "knowledge_validator.py",
            paper_name
        )

        # STEP 5: Neo4j Graph Building
        print("\n[4/4] Updating Neo4j knowledge graph...")

        run_script(
            ROOT_DIR / "services" / "neo4j_graph_builder.py",
            paper_name
        )

        print("\n===================================")
        print(" RESEARCH PAPER PROCESSED SUCCESSFULLY!")
        print("===================================")

        print("Paper:", selected_pdf.name)
        print("Chunks:", len(extracted_data["chunks"]))

    except Exception as error:
        print("\nPipeline Error:", error)


if __name__ == "__main__":
    main()
