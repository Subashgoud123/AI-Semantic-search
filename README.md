# AI-Semantic-search

## Installation

You need Python and pip installed. From the repository directory, create and
activate a virtual environment:

```bash
python -m venv .venv
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install the libraries used by the semantic search, FAISS, and ChromaDB examples:

```bash
python -m pip install --upgrade pip
python -m pip install pandas sentence-transformers faiss-cpu chromadb
```

## Run

Run the examples from the repository directory:

```bash
python main.py
```

The first run downloads the `all-MiniLM-L6-v2` model from Hugging Face, so it
requires an internet connection and may take longer than subsequent runs.
