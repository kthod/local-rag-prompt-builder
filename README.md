# Local RAG Prompt Builder Workshop

This is a modular retrieval-augmented prompt generator. It indexes UTF-8 text
files and searchable PDFs in a local persistent Chroma database, retrieves
relevant passages, and produces a complete prompt for manual use with the LLM
of your choice.

It will **not** call an LLM API or require a Chroma Cloud account.

## Layers

1. configuration and data models
2. UTF-8 text and searchable PDF loading
3. coherent overlapping chunking
4. a provider-neutral embedding interface and local implementation
5. persistent local Chroma storage
6. semantic candidate retrieval with local lexical reranking
7. provider-neutral prompt construction
8. pipeline orchestration and command-line interaction

## Setup

Install Python 3.11 or newer. Python 3.12 is the recommended version for this
project. Create a virtual environment and install the project from the
repository root.

On Linux or macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
pytest
```

On Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
pytest
```

The command-line application uses the local multilingual `BAAI/bge-m3` model
so Greek, English, and cross-language retrieval share one embedding space.
Model files are downloaded and cached on first use, so the first embedding run
takes longer and requires network access. Later embedding and database
operations run locally.

The BGE-M3 collection is named `rag_documents_bge_m3`. It is kept separate
from collections created with the previous multilingual MiniLM model or the
English-only `all-MiniLM-L6-v2` model. Every document must be re-indexed when
switching embedding spaces.

### Quick start after installation

Run commands from the repository root so the application consistently opens
the same `.rag-data/chroma` database:

```bash
cd /path/to/local-rag-prompt-builder
source .venv/bin/activate
python -m rag_prompt_builder status
```

The first `index` or `ask` command downloads and caches BGE-M3. BGE-M3 is a
large model, so the initial download is several gigabytes and CPU-only
indexing can take significantly longer than with MiniLM. After the download,
you can prevent unnecessary Hugging Face network checks:

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

These environment variables should only be set after BGE-M3 has downloaded
successfully. They apply to the current shell session.

If the database is empty, index a document once:

```bash
python -m rag_prompt_builder index documents/my_manual.txt
```

Then ask questions without indexing again:

```bash
python -m rag_prompt_builder ask \
  "What does the witness say about the incident?" \
  --source my_manual.txt \
  --show-retrieval
```

## Add a document and ask questions

The complete workflow has three stages:

1. save your content as a UTF-8 text file or searchable PDF;
2. index the file in the local vector database;
3. ask a question and copy the generated prompt into an LLM.

The application accepts UTF-8 text files and searchable PDFs. A searchable PDF
contains a text layer, so you can select and copy its words in a normal PDF
viewer. Image-only scanned PDFs require OCR before indexing. Word documents
are not supported yet.

### 1. Add your document

Place a text file anywhere you can access from the terminal. Keeping project
documents in a dedicated directory is convenient. For example:

```text
local-rag-prompt-builder/
├── documents/
│   └── my_manual.txt
├── examples/
├── src/
└── tests/
```

Create the directory if necessary:

```bash
mkdir -p documents
```

Then save or copy your content as `documents/my_manual.txt` or
`documents/my_manual.pdf`. The document may contain English, Greek, or a
mixture of supported languages. Clear headings, paragraph breaks, and
punctuation help the chunker preserve coherent sections.

### 2. Index and store the document

Activate the project's virtual environment whenever you open a new terminal:

```bash
source .venv/bin/activate
```

Index the document:

```bash
python -m rag_prompt_builder index documents/my_manual.txt
```

On Windows, use the corresponding path separator:

```powershell
python -m rag_prompt_builder index documents\my_manual.txt
```

The application performs the following work:

```text
UTF-8 text file
or searchable PDF
  -> coherent overlapping chunks
  -> multilingual embedding vectors
  -> local persistent Chroma database
```

The database is stored at `.rag-data/chroma` relative to the directory from
which you run the command. It remains available after the command exits; you
do not need to index the document again before every question.

The first indexing run downloads and caches the multilingual embedding model,
so it takes longer and requires an internet connection. After that, embedding
and database operations can run locally.

A successful command reports the number of stored chunks, for example:

```text
Indexed 27 chunks from documents/my_manual.txt
```

Check the total number of indexed chunks:

```bash
python -m rag_prompt_builder status
```

`status` reports chunks, not files or pages. A long document normally creates
many chunks.

To add more documents, run `index` once for each file:

```bash
python -m rag_prompt_builder index documents/policy.txt
python -m rag_prompt_builder index documents/technical_manual.pdf
```

If you edit an indexed file, run the same command again:

```bash
python -m rag_prompt_builder index documents/my_manual.txt
```

Re-indexing the same source path replaces that source's old chunks rather than
adding duplicates.

#### PDF behavior and limitations

PDFs are extracted page by page. The loader inserts a visible marker such as
`--- PDF PAGE 12 ---` before each non-empty page so page transitions remain in
the text sent to the chunker. Blank pages are skipped.

If no extractable text is found, indexing stops with a message asking you to
run OCR first. Password-protected PDFs are also rejected. PDF extraction does
not reproduce visual layout: multi-column pages, tables, diagrams, headers,
footers, and unusual fonts may yield text in an imperfect order. Inspect
retrieval with `--show-retrieval` when document layout is complex.

Example:

```bash
python -m rag_prompt_builder index documents/reference_manual.pdf
python -m rag_prompt_builder ask \
  "What is the emergency shutdown procedure?" \
  --source reference_manual.pdf \
  --show-retrieval
```

### 3. Ask a question

Pass the complete question as one quoted command-line argument:

```bash
python -m rag_prompt_builder ask "What is the recovery procedure?"
```

Greek questions work in exactly the same way:

```bash
python -m rag_prompt_builder ask "Ποια είναι η διαδικασία ανάκαμψης;"
```

The application embeds the question, retrieves 50 semantic candidates,
reranks them using exact lexical evidence, removes strongly overlapping
results, and includes the best ten passages in a complete grounded prompt.

The command does **not** generate the final answer. Its output contains:

- instructions for the LLM;
- the selected source passages;
- source filenames and chunk numbers;
- citation and grounding rules;
- your original question.

Copy the entire generated output and paste it into ChatGPT or another LLM. The
LLM should answer from the supplied passages and cite them as `[Passage 1]`,
`[Passage 2]`, and so forth.

### 4. Inspect retrieval and save a clean prompt

Use `--show-retrieval` to see which source chunks were selected:

```bash
python -m rag_prompt_builder ask \
  "Why was Project Helios cancelled?" \
  --show-retrieval
```

Retrieval diagnostics are written separately from the prompt. Save the clean
prompt to a file with `--output`:

```bash
python -m rag_prompt_builder ask \
  "Why was Project Helios cancelled?" \
  --show-retrieval \
  --output helios_prompt.txt
```

Open `helios_prompt.txt`, copy its complete contents, and paste them into the
LLM.

### 5. Restrict retrieval to one source

When you already know which document should contain the answer, use the exact
indexed filename:

```bash
python -m rag_prompt_builder ask \
  "Did the pilot fail?" \
  --source project_helios_long.txt \
  --show-retrieval
```

Without `--source`, the application searches every indexed document. With
`--source`, Chroma searches only chunks whose stored `source_filename` matches
the supplied value.

### Choose questions that match the retrieval workflow

The application is designed for focused fact lookup and bounded synthesis.
Questions containing a person, event, date, technical term, or other specific
anchor usually retrieve better evidence. Examples include:

```text
Σε ποιο νοσοκομείο πήγε ο μάρτυρας μετά την επίθεση;
Τι κατέθεσε η Μάγδα Φύσσα για την παρουσία της αστυνομίας;
Ποια ήταν η απόφαση του δικαστηρίου για το συγκεκριμένο αίτημα;
```

The application is not an exhaustive corpus-analysis engine. A request such
as "find every place where this person speaks" may have more matches than fit
in the retrieved passages. An interpretive request such as "find every place
where the President sides with the defence" requires examining and
classifying the entire document, not only the most relevant chunks.

For broad questions, ask for representative examples and avoid claiming that
the result is exhaustive:

```text
Δώσε μου αντιπροσωπευτικά παραδείγματα όπου η Πρόεδρος δέχεται αίτημα της
υπεράσπισης ή περιορίζει την πολιτική αγωγή. Μην παρουσιάσεις τον κατάλογο ως
εξαντλητικό.
```

For complete occurrence lists, use a full-text/entity search or implement a
separate corpus-wide analysis pass. Increasing `top_k` can improve recall, but
it also adds irrelevant passages and cannot guarantee completeness.

### Complete Greek example

Index the included long Greek document:

```bash
python -m rag_prompt_builder index \
  examples/platform_ariadne_greek_long.txt
```

Build and save a prompt:

```bash
python -m rag_prompt_builder ask \
  "Γιατί ανεστάλη η πανελλαδική ανάπτυξη της Πλατφόρμας Αριάδνη;" \
  --show-retrieval \
  --output ariadne_prompt.txt
```

The retrieved evidence should mention the funding gap of 640,000 euros, the
new electronic-seal certification requirement, and the grant deadline.

## How retrieval works

The `ask` workflow retrieves 50 semantic candidates by default, applies a
lightweight BM25 lexical reranker, and includes the best ten passages in the
generated prompt. This helps exact project names and technical terms without
sending extra passages to the LLM.

BGE-M3 accepts at most 8,192 tokens. The application deliberately uses focused
chunks of at most 512 content tokens with approximately 64 tokens of overlap,
so no stored passage is silently truncated during embedding.

Chunk ends prefer paragraph and sentence boundaries. The following chunk also
starts at a nearby paragraph, sentence, or word boundary. PDF page markers are
hard boundaries, so a chunk cannot mix the end of one page with the beginning
of another. Prompt selection rejects passages when at least half of the shorter
passage duplicates an already selected source range.

After changing chunking settings or upgrading the chunking implementation,
index each source again. Re-indexing a source replaces its older chunks.

## CLI reference

The examples in this README use the module form:

```bash
python -m rag_prompt_builder <command> [arguments] [options]
```

Installing the project also creates the equivalent executable:

```bash
rag-prompt-builder <command> [arguments] [options]
```

Display the application help and available commands with:

```bash
python -m rag_prompt_builder --help
```

Display help for one command with:

```bash
python -m rag_prompt_builder index --help
python -m rag_prompt_builder status --help
python -m rag_prompt_builder ask --help
```

### `index`: add or update one document

Syntax:

```text
python -m rag_prompt_builder index PATH
```

`PATH` is the path to one UTF-8 text file or searchable PDF. The `.pdf`
extension is recognized case-insensitively; other extensions are read as UTF-8
text. Relative paths are interpreted from the current terminal directory.
Absolute paths are also accepted.

Examples:

```bash
python -m rag_prompt_builder index documents/A.txt
python -m rag_prompt_builder index documents/B.txt
python -m rag_prompt_builder index /full/path/to/manual.pdf
```

Every file is divided into its own sequence of chunks. Chunk numbering starts
at zero for each source:

```text
A.txt -> chunks 0, 1, 2, ...
B.txt -> chunks 0, 1, 2, ...
```

Chunks remain unique because their IDs incorporate the resolved source path,
character range, and text. All indexed sources enter the same configured
collection and are searched together unless `ask --source` is used.

Running `index` again with the same source path replaces that file's previous
chunks. It does not duplicate them:

```bash
python -m rag_prompt_builder index documents/A.txt
```

Moving a file changes its resolved source path. If a previously indexed file
is moved, its old database records are not currently removed automatically.
Keep indexed files at stable paths or reset the database before reorganizing a
large collection.

The current CLI indexes one file per command; recursive directory indexing and
OCR are not implemented yet.

### `status`: count stored chunks

Syntax:

```text
python -m rag_prompt_builder status
```

Example output:

```text
Indexed chunks: 74
```

This is the total number of chunks in the active collection. It is not the
number of files, pages, or words. The `status` command does not load the
embedding model because it only reads the collection count.

### `ask`: retrieve evidence and build a prompt

Syntax:

```text
python -m rag_prompt_builder ask QUESTION \
  [-o OUTPUT | --output OUTPUT] \
  [--source SOURCE_FILENAME] \
  [--show-retrieval]
```

The question must be passed as one quoted argument:

```bash
python -m rag_prompt_builder ask "Why was the project suspended?"
python -m rag_prompt_builder ask "Γιατί ανεστάλη το έργο;"
```

By default, `ask` searches all indexed sources, selects evidence, and prints a
complete prompt to standard output. It does not call an LLM and does not write
an answer.

#### `-o PATH` or `--output PATH`

Write the complete generated prompt to a UTF-8 file:

```bash
python -m rag_prompt_builder ask \
  "Why was the project suspended?" \
  --output generated_prompt.txt
```

The prompt is still printed to the terminal. Existing output files are
overwritten. The output contains only the assembled LLM prompt, not an LLM
answer.

#### `--show-retrieval`

Show the selected source filename, chunk number, and original vector distance:

```bash
python -m rag_prompt_builder ask \
  "Why was the project suspended?" \
  --show-retrieval
```

Diagnostics are written to standard error, separately from the prompt. The
displayed distance is the original Chroma vector distance; final ordering can
differ because lexical reranking is also applied. With cosine distance, a
smaller vector distance generally indicates greater semantic similarity.

#### `--source SOURCE_FILENAME`

Restrict retrieval to one exact stored filename:

```bash
python -m rag_prompt_builder ask \
  "Why was the project suspended?" \
  --source platform_ariadne_greek_long.txt
```

Supply only the filename, not its complete path. The filter is an exact
filename match. Use unique filenames: if two indexed files in different
directories share the same filename, `--source` can match chunks from both.

Options can be combined:

```bash
python -m rag_prompt_builder ask \
  "Γιατί ανεστάλη η πανελλαδική ανάπτυξη της Αριάδνης;" \
  --source platform_ariadne_greek_long.txt \
  --show-retrieval \
  --output ariadne_prompt.txt
```

## Database persistence, reset, and switching

### Persistence between runs

Indexed chunks and vectors are stored persistently. Closing the terminal,
deactivating the virtual environment, restarting the computer, or reopening
the application does not remove them.

After indexing documents once, a later session normally requires only:

```bash
cd /path/to/local-rag-prompt-builder
source .venv/bin/activate
python -m rag_prompt_builder status
python -m rag_prompt_builder ask "Your question"
```

Index a source again only when:

- it is new;
- its contents changed;
- its location changed;
- the chunking behavior or settings changed;
- the embedding model changed;
- you selected a new or reset database.

### Default database and collection

The defaults are defined by `AppConfig` in
`src/rag_prompt_builder/config.py`:

```python
database_path: Path = Path(".rag-data/chroma")
collection_name: str = "rag_documents_bge_m3"
```

The relative database path is resolved from the terminal's current working
directory. Run commands from the repository root to consistently use:

```text
local-rag-prompt-builder/.rag-data/chroma
```

The `.rag-data` directory is ignored by Git and should not be committed.

### Safely reset the active database

The CLI does not currently provide a `reset` command. The safest reset is to
rename the database directory, preserving it as a recoverable backup.

First, confirm that the terminal is in the repository root:

```bash
pwd
```

On Linux or macOS:

```bash
mv .rag-data/chroma .rag-data/chroma-backup
python -m rag_prompt_builder status
```

On Windows PowerShell:

```powershell
Rename-Item .rag-data\chroma chroma-backup
python -m rag_prompt_builder status
```

The next application command creates a new empty Chroma database and
collection. `status` should report:

```text
Indexed chunks: 0
```

Resetting the database deletes no original source files. You must index the
desired text or PDF files into the new database before asking questions. If
the backup name already exists, choose a unique name such as
`chroma-backup-2026-09-04`.

Permanent deletion is also possible, but it is irreversible:

```bash
rm -rf .rag-data/chroma
```

On Windows PowerShell:

```powershell
Remove-Item -Recurse -Force .rag-data\chroma
```

Only run these deletion commands from the repository root after verifying the
exact path. Renaming the directory is preferable when a backup may be useful.

### Restore a database backup

Make sure no application command is using the database. If a new active
database exists, preserve it first:

```bash
mv .rag-data/chroma .rag-data/chroma-new
mv .rag-data/chroma-backup .rag-data/chroma
python -m rag_prompt_builder status
```

### Switch between databases

The current CLI does not have a `--database` option. To maintain separate
databases, assign each one a different `database_path` in `AppConfig`:

```python
database_path: Path = Path(".rag-data/ariadne-chroma")
```

For another document set, change it to a different path:

```python
database_path: Path = Path(".rag-data/technical-manuals-chroma")
```

Because the project is installed in editable mode, the next CLI invocation
uses the changed configuration. Switching back to an earlier path reopens its
existing vectors; those files do not need to be indexed again.

A newly selected database starts empty and must be populated once:

```bash
python -m rag_prompt_builder index documents/A.txt
python -m rag_prompt_builder index documents/B.txt
```

You can alternatively change `collection_name` to create another logical
collection inside the same Chroma database directory. Keep collections built
with different embedding models separate because vectors from incompatible
embedding spaces cannot be compared.

For frequent switching, a future CLI enhancement should expose explicit
`--database` and `--collection` options instead of requiring a configuration
edit.

## Evaluation

Run the deterministic unit and chunking tests:

```powershell
pytest
pytest tests/test_chunking_properties.py -v
```

Run the opt-in retrieval-quality suite with the real multilingual model:

```powershell
$env:RUN_MODEL_EVALS = "1"
pytest tests/test_retrieval_quality.py -v -s
```

On Linux or macOS, use:

```bash
RUN_MODEL_EVALS=1 pytest tests/test_retrieval_quality.py -v -s
```

The first model evaluation downloads the embedding model. To force later runs
to use only the cached files, also set `HF_HUB_OFFLINE=1`.

## Commit and push changes to GitHub

This section assumes the repository was cloned from GitHub and already has an
`origin` remote. Inspect the current branch, remote, and changed files first:

```bash
git branch --show-current
git remote -v
git status --short
git diff
```

Run the tests before committing:

```bash
pytest
```

Stage only the files intended for the commit. For example:

```bash
git add README.md pyproject.toml src tests scripts examples
git status --short
```

Review the staged patch and make sure it contains no database files, model
weights, passwords, tokens, or other secrets:

```bash
git diff --cached
```

Create the commit:

```bash
git commit -m "Switch embeddings to BGE-M3"
```

Push the current `main` branch to its existing `origin` remote:

```bash
git push origin main
```

If this is the first push of a new local branch, publish it and set its
upstream with:

```bash
git push -u origin BRANCH_NAME
```

For an HTTPS remote, GitHub does not accept an account password for Git
operations. Authenticate with GitHub CLI, Git Credential Manager, or enter a
personal access token when Git asks for a password. If you do not have write
permission to `origin`, fork the repository, configure the fork as your push
remote, push a branch there, and open a pull request.
