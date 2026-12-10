# Bhagavad Gita RAG (Beginner Guide)

A simple Retrieval-Augmented Generation (RAG) app for students learning basic RAG.  
You type a life problem, and the app finds relevant teachings from **The Bhagavad Gita** (`gita.pdf`) using **sentence chunking** and a **Chroma vector database**, then uses **Gemini** to explain how that teaching helps you.

---

## How Basic RAG Works Here

1. **Load PDF**: Read pages from `gita.pdf`.
2. **Sentence Chunking**: Split the text into individual English sentences.
3. **Vector Database**: Convert sentences into embeddings (vectors) and store them in ChromaDB (`db/`).
4. **Retrieve + Generate**: Search ChromaDB for the 5 sentences closest to your life problem, then send them to Gemini to write a helpful response.

---

## How to Run

1. Open terminal and go to the project folder:
   ```bash
   cd /Users/kushagragoel/Desktop/rag
   ```

2. (If not already installed) install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Make sure `.env` has your Gemini API key:
   ```env
   GEMINI_API_KEY=your_api_key_here
   GEMINI_MODEL=gemini-3.5-flash-lite
   ```

4. Run the interactive program:
   ```bash
   python3 gita_rag.py
   ```
   Type your life problem at `Your problem:` and press Enter. Type `exit` to quit.

   Or ask a single question directly:
   ```bash
   python3 gita_rag.py "I am stressed about my exams"
   ```

> **Note:** On the very first run, indexing all 447 pages of `gita.pdf` into `db/` takes a few minutes. Every run after that reuses `db/` and answers in a few seconds.

---

## Full Code (`gita_rag.py`)

```python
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
    """Read PDF pages and split into clean English sentences."""
    reader = PdfReader(pdf_path)
    sentences = []

    for page in reader.pages:
        text = page.extract_text() or ""
        # Basic sentence chunking on ., !, or ?
        for raw in re.split(r"(?<=[.!?])\s+", text):
            sentence = " ".join(raw.split())
            # Keep readable English sentences and skip short/garbled Sanskrit font lines
            if len(sentence) >= 40 and sum(c.isascii() and c.isalpha() for c in sentence) / len(sentence) > 0.65:
                sentences.append(sentence)

    return sentences


def get_vector_db():
    """Open ChromaDB and index the PDF once if the collection is empty."""
    client = chromadb.PersistentClient(path=DB_PATH)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    if collection.count() == 0:
        print("Indexing gita.pdf into vector database (first run only)...")
        sentences = load_pdf_sentences(PDF_PATH)
        # Add in batches so Chroma stays fast
        batch_size = 500
        for i in range(0, len(sentences), batch_size):
            batch = sentences[i : i + batch_size]
            ids = [f"s_{i + j}" for j in range(len(batch))]
            collection.add(documents=batch, ids=ids)
        print(f"Stored {collection.count()} sentence chunks.")

    return collection


def ask_gita(problem: str, collection) -> str:
    """Retrieve matching Gita sentences and generate helpful guidance."""
    # 1. Search vector DB for top 5 relevant sentences
    results = collection.query(query_texts=[problem], n_results=5)
    matches = results["documents"][0]
    context = "\n".join(f"- {m}" for m in matches)

    # 2. Ask Gemini to answer using only the retrieved Gita context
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
```

---

## Line-by-Line Code Explanation

### 1. Imports and Configuration
- `import os` — lets Python read environment variables (like `GEMINI_API_KEY`).
- `import re` — regular expressions module, used to split text into sentences.
- `import sys` — lets us read command-line arguments (`sys.argv`).
- `import chromadb` — the vector database used to store and search sentence embeddings locally.
- `from dotenv import load_dotenv` — loads variables from the `.env` file into `os.environ`.
- `from google import genai` — official Google Gemini SDK used to generate the final answer.
- `from pypdf import PdfReader` — reads text from `gita.pdf`.
- `load_dotenv()` — executes the `.env` load right away.
- `PDF_PATH = "gita.pdf"` — path to the Bhagavad Gita PDF file.
- `DB_PATH = "db"` — folder where ChromaDB saves vectors on disk.
- `COLLECTION_NAME = "bhagavad_gita"` — name of the table/collection inside ChromaDB.
- `MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")` — reads model name from `.env`, defaulting to `gemini-3.5-flash-lite`.

### 2. `load_pdf_sentences(pdf_path)` — PDF Loading & Sentence Chunking
- `reader = PdfReader(pdf_path)` — opens `gita.pdf`.
- `sentences = []` — empty list to hold all clean sentences.
- `for page in reader.pages:` — loops through every page of the PDF.
- `text = page.extract_text() or ""` — extracts text from the current page (or `""` if the page is blank).
- `for raw in re.split(r"(?<=[.!?])\s+", text):` — splits the page text wherever `.`, `!`, or `?` is followed by whitespace (basic sentence chunking).
- `sentence = " ".join(raw.split())` — removes extra newlines and extra spaces inside the sentence.
- `if len(sentence) >= 40 and sum(c.isascii() and c.isalpha() for c in sentence) / len(sentence) > 0.65:` — keeps sentences with at least 40 characters where over 65% of characters are normal English letters. This filters out page numbers and legacy-encoded Sanskrit symbols.
- `sentences.append(sentence)` — adds the valid sentence to the list.
- `return sentences` — returns all extracted sentences.

### 3. `get_vector_db()` — Vector Database Setup & Indexing
- `client = chromadb.PersistentClient(path=DB_PATH)` — opens (or creates) a local ChromaDB database in the `db/` folder so data stays saved between runs.
- `collection = client.get_or_create_collection(name=COLLECTION_NAME)` — gets the `bhagavad_gita` collection, or creates it if it does not exist yet. ChromaDB automatically uses its built-in local embedding model (`all-MiniLM-L6-v2`).
- `if collection.count() == 0:` — checks if the database is empty so we only index `gita.pdf` once.
- `sentences = load_pdf_sentences(PDF_PATH)` — gets all sentences from the PDF.
- `batch_size = 500` — processes 500 sentences at a time so ChromaDB inserts smoothly.
- `for i in range(0, len(sentences), batch_size):` — loops over the sentences in chunks of 500.
- `batch = sentences[i : i + batch_size]` — slices the next 500 sentences.
- `ids = [f"s_{i + j}" for j in range(len(batch))]` — creates unique IDs (`s_0`, `s_1`, ...) required by ChromaDB.
- `collection.add(documents=batch, ids=ids)` — converts the sentences into vectors and saves them into ChromaDB.
- `return collection` — returns the ready-to-search collection.

### 4. `ask_gita(problem, collection)` — Retrieval & Answer Generation
- `results = collection.query(query_texts=[problem], n_results=5)` — embeds the user's `problem` and finds the 5 most semantically similar sentences in ChromaDB.
- `matches = results["documents"][0]` — extracts the list of 5 matched sentence strings.
- `context = "\n".join(f"- {m}" for m in matches)` — formats those 5 sentences as bullet points.
- `prompt = f"""..."""` — builds the instruction for Gemini containing both the user's `problem` and the retrieved `context`.
- `client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))` — initializes the Gemini client with your API key from `.env`.
- `response = client.models.generate_content(model=MODEL_NAME, contents=prompt)` — sends the prompt to Gemini and gets the response.
- `return response.text` — returns the generated text.

### 5. `if __name__ == "__main__":` — Running the App
- `db = get_vector_db()` — opens the vector database (and indexes on the first run).
- `if len(sys.argv) > 1:` — checks if the user passed a question directly in the terminal command.
- `user_problem = " ".join(sys.argv[1:])` — joins the command-line words into one question string and prints `ask_gita(user_problem, db)`.
- `else:` — if no question was passed on the command line, starts an interactive loop:
  - `user_problem = input("\nYour problem: ").strip()` — asks the user to type their problem.
  - `if not user_problem or user_problem.lower() in {"exit", "quit"}: break` — exits when input is empty or `exit`/`quit`.
  - `print("\n" + ask_gita(user_problem, db))` — prints the Bhagavad Gita answer.
