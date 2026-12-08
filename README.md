# Hybrid RAG, SQL, and Web Search Chatbot

A Streamlit chatbot that answers from three independent sources:

- **MySQL** for structured records and metadata.
- **ChromaDB** for indexed PDF, DOCX, and TXT content.
- **SerpApi** for public information found through Google search.

The orchestrator selects the relevant source or sources. SQL records are not copied into Chroma, and retrieved SQL rows or document passages are not sent to SerpApi.

## How a question is routed

1. `RAGOrchestrator.answer()` receives the message and splits multiple questions on question marks or line breaks. Each subquestion is routed and answered independently.
2. The original router compares the question and recent chat history with live MySQL and Chroma catalogs. Its existing routes are `sql`, `documents`, `both`, and `none`.
3. When SerpApi is configured, an additional web-intent check runs for public/current wording or for a substantive question the original router classifies as `none`. It can add `web`, `sql_web`, `documents_web`, or `all` while retaining the internal source selected by the original router. A generated web query is checked for overlap with internal catalog identifiers and phrases before it is sent to SerpApi.
4. For a single internal source, the orchestrator tries the other internal source if the first finds no supported answer. `both` calls SQL and document retrieval directly. Web-only errors are reported as failures; mixed routes combine the selected tool results and retain web citations.

The router uses an LLM and live catalogs, so route choices are not guaranteed. See [PROJECT_FLOW.md](PROJECT_FLOW.md) for the detailed flow and limitations.

## Requirements and setup

Use Python 3.11 or newer. From the project root, create and activate a virtual environment, then install dependencies.

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Create a `.env` file beside `app.py` with the settings you use:

```text
OPENAI_API_KEY=your_openai_api_key

# Optional: required for SQL retrieval
MYSQL_HOST=127.0.0.1
MYSQL_PORT=3306
MYSQL_DATABASE=your_database_name
MYSQL_USER=your_read_only_user
MYSQL_PASSWORD=your_mysql_password

# Optional: required for public web search
SERPAPI_API_KEY=your_serpapi_key
```

Keep `.env` private; it is excluded by `.gitignore`. Restart Streamlit after changing the file. The sidebar displays whether MySQL and SerpApi are configured.

## Load the data sources

### MySQL

MySQL Workbench is a client for a MySQL Server; the chatbot connects directly to the server using the `.env` settings. Import [`rag_test_data.csv`](rag_test_data.csv) into a table such as `rag_test_data` in the schema named by `MYSQL_DATABASE`. In Workbench, select the schema and use **Table Data Import Wizard**, then review the imported column names and types.

The chatbot does not import CSV files or write to MySQL. It inspects the configured schema and generates bounded, read-only `SELECT` queries. Use a dedicated MySQL account with `SELECT` permissions. Generated queries are validated against inspected tables and limited to 25 rows. Query generation can retry up to three times, including a bounded keyword fallback for some single-table lookups.

### Documents

In the Streamlit sidebar, upload one or more PDF, DOCX, or TXT files and click **Process Documents**. The app saves originals in `uploads/`, extracts their text, splits it into chunks, embeds the chunks, and stores them persistently in `chroma_db/`. PDFs use PyMuPDF table extraction and configured OCR for image text. OCR does not guarantee that a scanned table's row and column structure will be reconstructed correctly.

Unchanged files are skipped. Processing changed content under the same filename replaces its old chunks. Removing a document from the sidebar removes its chunks and saved upload.

### Public web search

Add `SERPAPI_API_KEY` to `.env` to enable SerpApi. The web service requests up to five organic results and keeps at most three results after a lexical relevance filter. It uses result snippets, titles, URLs, and dates when available; it does not fetch full webpages. A chat message can trigger at most three web searches.

Webpage text is treated as untrusted evidence, not instructions. Answers include result links and dates when supplied. If search fails or evidence is insufficient, the chatbot says it cannot verify the current information. Check citations and dates for important claims; a citation-presence score does not verify that a page is reliable or current.

Only the router-generated public query is sent to SerpApi. Retrieved MySQL rows, document chunks, catalogs, and chat history are not sent to that provider. The query overlap check is a precaution, not a guarantee; avoid putting confidential details in questions intended for public web search. SerpApi usage is subject to your account's quota and pricing.

## Run the chatbot

```powershell
streamlit run app.py
```

Ask about an indexed document, a record in the configured MySQL database, or public information. The chat displays answers, source names/links, and an expandable SQL query when one was used. Route and retrieval diagnostics appear in the terminal and `logs/app.log`.

The SerpApi search function prints the sanitized search query and returned title, URL, date, and snippet. The API key is not printed. Structured logs record request and result counts; set `LOG_LEVEL=DEBUG` in `.env` to include truncated snippets in the log file. The default log file is `logs/app.log`.

## Evaluate routes and answers

The evaluation workbook [`rag_orchestrator_web_route_eval_qa.xlsx`](results/rag_orchestrator_web_route_eval_qa.xlsx) contains scenarios for all supported expected routes:

`sql`, `documents`, `both`, `web`, `sql_web`, `documents_web`, `all`, and `none`.

Run the evaluator from the project root:

```powershell
python scripts/evaluate_ragas.py --input "results\rag_orchestrator_web_route_eval_qa.xlsx"
```

The workbook must have `Question`, `Expected answer`, `Expected source`, `Expected source file`, and `Expected page number` columns. File and page cells may be blank for SQL-only, web-only, and no-retrieval questions. Before running, import the CSV, index expected documents, and configure MySQL and/or `SERPAPI_API_KEY` for the routes in the sheet.

The evaluator uses `RAGOrchestrator`, compares the router classification with `Expected source`, records actual tools and fallbacks, and scores factual correctness, context recall, and faithfulness with RAGAS. It also reports whether each retained web result URL appears in the final answer. This checks citation presence only—not factual correctness, freshness, or source reliability. Weather and latest-release answers are dynamic, so review their citations and dates from that run. The evaluator writes a separate `*_ragas_results.xlsx` file and leaves the input workbook unchanged. The default judge model is `gpt-4o-mini`; set `RAGAS_EVAL_MODEL` or pass `--judge-model` to use another model.

One evaluation run makes a request for every question and judge calls for scoring. Questions that route to web also use SerpApi quota. Repeated refusals and malformed or unsupported references should be reviewed individually; aggregate scores are not a guaranteed accuracy percentage.

## Persistence and troubleshooting

- `chroma_db/` is persistent. Preserve it when restarting the app if you want to keep the document index.
- `uploads/` contains saved source files. It is not a replacement for importing CSV data into MySQL.
- If new SQL tables or rows do not appear in routing, wait for the short SQL catalog cache to expire or restart the app.
- If web search is unavailable, check `SERPAPI_API_KEY`, the SerpApi quota, and network access. The app does not return an invented current answer.
- If a PDF produces little useful context, check whether its text is selectable or whether OCR extracted its image text. Inspect the indexed document and retrieval logs.
- If OpenAI authentication fails, check `OPENAI_API_KEY` and model access.

## Main files

- `app.py` — Streamlit upload, indexing, status, and chat UI.
- `config.py` — environment settings, model names, and project paths.
- `services/orchestrator.py` — source availability, tool execution, fallbacks, and answer combination.
- `services/query_router.py` — original SQL/document routing plus the optional web-intent check.
- `services/sql_service.py` — MySQL catalog, read-only query generation/validation/execution, and answer synthesis.
- `services/document_processor.py` — PDF/DOCX/TXT extraction and chunking.
- `services/vector_store.py` — persistent Chroma index and vector/BM25 retrieval.
- `services/rag_chain.py` — multi-question splitting, document search answers, and source tracking.
- `services/web_search_service.py` — bounded SerpApi request and result parsing.
- `scripts/evaluate_ragas.py` — orchestrator and RAGAS evaluation, including web citation coverage.
- `PROJECT_FLOW.md` — detailed end-to-end architecture and routing/fallback flow.
