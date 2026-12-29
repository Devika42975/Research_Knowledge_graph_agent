import pymupdf as fitz
import json
import re
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = ROOT_DIR / "uploads"
OUTPUT_DIR = ROOT_DIR / "extracted_data"


def clean_text(text):
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def create_chunks(pages, chunk_size=3000, overlap=300):

    chunks = []

    for page in pages:
        text = page["text"]
        page_number = page["page_number"]

        start = 0

        while start < len(text):

            end = start + chunk_size
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "chunk_id": len(chunks) + 1,
                    "page_number": page_number,
                    "text": chunk_text
                })

            start += chunk_size - overlap

    return chunks


def extract_pdf(pdf_path):

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    document = fitz.open(pdf_path)

    try:

        pages = []

        for page_number, page in enumerate(document, start=1):

            raw_text = page.get_text("text")
            cleaned_text = clean_text(raw_text)

            pages.append({
                "page_number": page_number,
                "text": cleaned_text,
                "has_text": bool(cleaned_text)
            })

        return {
            "filename": pdf_path.name,
            "total_pages": len(document),
            "metadata": document.metadata,
            "pages": pages,
            "chunks": create_chunks(pages)
        }

    finally:
        document.close()


def save_extracted_data(data, output_path):

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)

    print(f"\nExtracted data saved to: {output_path}")


if __name__ == "__main__":

    print("\nRESEARCH PAPER PDF PROCESSOR")
    print("----------------------------")

    pdf_files = sorted(UPLOAD_DIR.glob("*.pdf"))

    if not pdf_files:
        print("No PDF files found in uploads folder.")
        raise SystemExit

    print("\nAvailable PDF files:\n")

    for index, pdf in enumerate(pdf_files, start=1):
        print(f"{index}. {pdf.name}")

    try:

        choice = int(input("\nEnter the PDF number to process: "))

        if choice < 1 or choice > len(pdf_files):
            raise ValueError("Invalid PDF selection.")

        selected_pdf = pdf_files[choice - 1]

        print(f"\nSelected PDF: {selected_pdf.name}")
        print("Processing...")

        extracted_data = extract_pdf(selected_pdf)

        output_file = OUTPUT_DIR / f"{selected_pdf.stem}.json"

        save_extracted_data(extracted_data, output_file)

        print("\nPDF PROCESSING COMPLETED!")
        print("Filename:", extracted_data["filename"])
        print("Total pages:", extracted_data["total_pages"])
        print("Total chunks:", len(extracted_data["chunks"]))

        for page in extracted_data["pages"]:
            print(
                f"Page {page['page_number']}: "
                f"{len(page['text'])} characters"
            )

    except Exception as error:
        print("Error:", error)
