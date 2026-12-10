import os
import re
import sys
import chromadb
from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader

load_dotenv()

PDF_PATH = "gita.pdf"
DB_PATH = "db"
COLLECTION_NAME = "bhagavad_gita"
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


def load_pdf_sentences(pdf_path: str) -> list[str]:
    reader = PdfReader(pdf_path)
    sentences = []

    for page in reader.pages:
        text = page.extract_text() or ""
        for raw in re.split(r"(?<=[.!?])\s+", text):
            sentence = " ".join(raw.split())
            if len(sentence) >= 40 and sum(c.isascii() and c.isalpha() for c in sentence) / len(sentence) > 0.65:
                sentences.append(sentence)

    return sentences


def get_vector_db():
    client = chromadb.PersistentClient(path=DB_PATH)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    if collection.count() == 0:
        print("Indexing gita.pdf into vector database (first run only)...")
        sentences = load_pdf_sentences(PDF_PATH)
        batch_size = 500
        for i in range(0, len(sentences), batch_size):
            batch = sentences[i : i + batch_size]
            ids = [f"s_{i + j}" for j in range(len(batch))]
            collection.add(documents=batch, ids=ids)
        print(f"Stored {collection.count()} sentence chunks.")

    return collection


def ask_gita(problem: str, collection) -> str:
    results = collection.query(query_texts=[problem], n_results=5)
    matches = results["documents"][0]
    context = "\n".join(f"- {m}" for m in matches)

    prompt = f"""You are a gentle, wise guide sharing teachings from the Bhagavad Gita.
A person shares this life problem:
"{problem}"

Relevant excerpts from the Bhagavad Gita:
{context}

Using the excerpts above:
1. Quote or state one key phrase/teaching from the Bhagavad Gita that relates to their problem.
2. Briefly explain how it eases their worry or helps them overcome the problem.
"""

    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    response = client.models.generate_content(model=MODEL_NAME, contents=prompt)
    return response.text


if __name__ == "__main__":
    db = get_vector_db()

    if len(sys.argv) > 1:
        user_problem = " ".join(sys.argv[1:])
        print(ask_gita(user_problem, db))
    else:
        print("Ask about any life problem (type 'exit' to quit):")
        while True:
            user_problem = input("\nYour problem: ").strip()
            if not user_problem or user_problem.lower() in {"exit", "quit"}:
                break
            print("\n" + ask_gita(user_problem, db))
