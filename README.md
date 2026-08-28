# Local RAG Prompt Builder Workshop

This is a modular retrieval-augmented prompt generator. It indexes UTF-8 text
in a local persistent Chroma database, retrieves relevant passages, and
produces a complete prompt for manual use with the LLM of your choice.

It will **not** call an LLM API or require a Chroma Cloud account.

## Layers

1. configuration and data models
2. UTF-8 document loading
3. coherent overlapping chunking
4. a provider-neutral embedding interface and local implementation
5. persistent local Chroma storage
6. semantic retrieval
7. provider-neutral prompt construction
8. pipeline orchestration and command-line interaction

## Checkpoint 1 setup (Windows PowerShell)

Install a current 64-bit CPython release if `py --version` and
`python --version` both fail. Python 3.12 is a conservative choice for this
workshop; during installation, enable the Python launcher or add Python to
`PATH`.

Then, from this directory:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
pytest
```

The first exercise deliberately leaves one test failing until you implement
`build_environment_report`.

The command-line application uses the local
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` model so Greek,
English, and cross-language retrieval share one embedding space. Model files
are downloaded and cached on first use, so the first embedding run takes
longer and requires network access. Later embedding and database operations
run locally.

The multilingual collection is named `rag_documents_multilingual`. It is kept
separate from any earlier collection built with the English-only
`all-MiniLM-L6-v2` model. Every document must be re-indexed when switching
embedding spaces.

## Commands

```powershell
python -m rag_prompt_builder index examples\project_aegis_greek.txt
python -m rag_prompt_builder status
python -m rag_prompt_builder ask "Γιατί ακυρώθηκε το Έργο Αιγίς;"
python -m rag_prompt_builder ask "Γιατί ακυρώθηκε το Έργο Αιγίς;" --output prompt.txt
```
