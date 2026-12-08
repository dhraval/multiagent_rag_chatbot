# Project Flow: SQL, Document, and Web Retrieval

The application is a Streamlit chat UI with an orchestrator and three independent retrieval tools:

- **MySQL / SQL** — structured records, metadata, aggregates, and text fields. The project includes `rag_test_data.csv` as sample SQL data.
- **Chroma / document RAG** — content from indexed PDF, DOCX, and TXT files.
- **SerpApi / web search** — public information found through Google search results.

These sources are not automatically synchronized. Uploading a PDF does not import its contents into MySQL; importing CSV data into MySQL does not add it to Chroma.

## 1. Configure and prepare sources

### MySQL and CSV data

The chatbot connects directly to MySQL Server. MySQL Workbench is used to manage the server and import data; it is not the chatbot's database connection. Put `MYSQL_HOST`, `MYSQL_PORT`, `MYSQL_DATABASE`, `MYSQL_USER`, and `MYSQL_PASSWORD` in `.env`. `MYSQL_DATABASE` must identify the schema containing the table to query.

Import `rag_test_data.csv` with MySQL Workbench's **Table Data Import Wizard**, review column names and types, and choose a table name such as `rag_test_data`. The app does not import CSV files or write records. It discovers the configured schema's tables and columns at runtime. Use a MySQL account limited to `SELECT` for this app.

The SQL catalog is cached briefly (30 seconds by default). After schema changes, it may take until the cache expires for routing previews to reflect those changes. SQL queries execute against MySQL directly.

### Documents

1. Select one or more PDF, DOCX, or TXT files in the Streamlit sidebar and click **Process Documents**.
2. `app.py` saves source files under `uploads/` and calls `services/document_processor.py`.
3. The document processor extracts text, uses PyMuPDF table extraction and configured OCR for PDF image text, then splits the text into overlapping chunks with source/page metadata.
4. `services/vector_store.py` embeds and stores chunks in persistent `chroma_db/`. Unchanged files are skipped; changed content with the same filename replaces old chunks.
5. Removing an indexed file deletes its Chroma chunks and saved upload.

OCR may recognize text from scans, but it cannot guarantee that a scanned table's rows and columns are reconstructed correctly.

### SerpApi web search

Add `SERPAPI_API_KEY=your_key` to `.env`, then restart Streamlit. The key remains server-side; the sidebar reports whether web search is configured. Without a key, the internal SQL and document paths remain available.

`SerpApiWebSearchService` uses SerpApi's Google Search API. It requests up to five organic results, validates result URLs as HTTP(S), and returns titles, snippets, URLs, and available publication dates. `RAGOrchestrator` ranks the results with query-token overlap and keeps at most three for answer synthesis. It does not fetch whole webpages. A message can trigger at most three web requests.

The answer prompt treats titles and snippets as untrusted evidence, ignores instructions found in webpage content, asks for reliable/recent results, and cites result titles and URLs. The search result date is used when supplied; dates are not guaranteed to exist, and the app does not open pages to independently verify them. If web search fails or the results are insufficient, the bot should say it cannot verify the current information rather than inventing facts.

The optional web-intent prompt creates a concise public-only query. The SerpApi service receives that query only; it does not receive SQL rows, document chunks, live catalogs, or chat history. A check blocks known internal identifiers and matching three-token catalog phrases, but this heuristic cannot guarantee that every sensitive term is detected. Avoid putting confidential information in questions intended for web search.

The console prints the sanitized search query and each accepted result's title, URL, date, and snippet. Structured logs record search requests and counts in `logs/app.log`; `LOG_LEVEL=DEBUG` also records truncated snippets. The API key is not printed or included in log messages.

SerpApi quotas and pricing can change. Check [SerpApi pricing](https://serpapi.com/pricing) before planning usage. The app's limits reduce per-message volume; they do not change the provider's account quota.

## 2. Question and routing flow

1. **Streamlit receives a question.** `app.py` passes the current question, recent chat, Chroma store, SQL service, and selected document `top_k` to `RAGOrchestrator.answer()`.
2. **The message is split when needed.** `split_questions()` separates subquestions on question marks or line breaks. Each subquestion is routed independently. Results and refusals are then combined for the chat response.
3. **The orchestrator checks availability and builds live catalogs.** It checks whether SQL is configured and Chroma has indexed chunks. The SQL catalog describes tables, columns, row counts, and optionally sample values. The document catalog describes indexed filenames and previews. The catalogs help routing adapt to data changes.
4. **The original router runs first.** `QueryRouter` uses its existing prompt and structured route schema to choose `sql`, `documents`, `both`, or `none`. SQL and document routing remain the original path.
5. **The optional web-intent check runs when appropriate.** It is considered when the question contains a public/current search signal (such as “latest”, “today”, “weather”, or “search the web”), or when the original router returns `none` for a substantive question. Greetings and small talk skip this check. It may add a web route while preserving the original internal route:

   | Original route | If public web evidence is also needed |
   |---|---|
   | `none` | `web` |
   | `sql` | `sql_web` |
   | `documents` | `documents_web` |
   | `both` | `all` |

   The web-intent check can decline web search when the question is already answered internally or when it cannot form a public-only query. If that check fails, the original SQL/document route is preserved.
6. **The selected tools run.** SQL and document retrieval remain separate services. A web call receives only the query produced by the web-intent check, never the SQL/document results.
7. **The orchestrator handles results and fallbacks.** For a single SQL or document route, if the selected internal source finds no supported answer, it tries the other available internal source. `both` calls SQL and document search and combines their answers. `web` reports search failures directly. `sql_web`, `documents_web`, and `all` call their selected tools and synthesize their results while preserving citations and noting missing/failed evidence.
8. **The UI displays the answer and sources.** Answers can include database table names, document filenames, and clickable web citations. SQL queries are available in an expander.

The router is an LLM classifier, so it can occasionally choose the wrong route. Check the route and tool logs when diagnosing a response.

## 3. SQL retrieval details

1. `SQLService.catalog()` reads the configured schema and caches a prompt-ready description for a short time.
2. `SQLService.query()` gives the question, inspected schema, and recent chat history to the SQL model. It requests a single MySQL `SELECT` statement, only from inspected tables/columns, without `SELECT *`, with a maximum `LIMIT` of 25.
3. The generated query is cleaned and validated, then executed in a read-only transaction. Query generation/execution can retry up to three attempts. When appropriate, a bounded keyword fallback searches relevant text columns in a single table.
4. `SQLService.answer()` gives returned rows to the answer model and requests a concise complete sentence. If the model refuses despite nonempty rows, a generic formatter presents the returned values. A nonempty result indicates rows were retrieved; it does not guarantee every part of a multi-part question was answered.
5. The orchestrator uses the SQL result signal to return the answer or try the other internal source. The UI can display the SQL query and table source.

The chatbot does not run `INSERT`, `UPDATE`, `DELETE`, DDL, or file-loading statements. Load and modify data through your normal database tools, not chat.

## 4. Document retrieval details

1. `RAGService.answer()` may rewrite a follow-up question into a standalone query using recent chat history.
2. `VectorStoreService.search()` combines dense vector similarity and BM25 keyword ranking using reciprocal-rank fusion. It boosts exact identifiers, adds lexical-coverage reranking, and restricts retrieval to a named file when the user specifies one.
3. The configured `top_k` chunks are passed to an answer prompt with source context. The model must answer from retrieved passages; otherwise the service marks the question as unanswered.
4. The orchestrator may try SQL when document retrieval does not find an answer. Document chunks retain filename and page metadata.

## 5. Supported routes and examples

| Expected source | Example | Tools called |
|---|---|---|
| `sql` | “Who authored the API Rate Limiting & Quotas record?” | MySQL |
| `documents` | “What three features are listed in Innovation-tech.pdf?” | Chroma |
| `both` | “Who authored the API record? Who prepared the SmartHome report?” | SQL and Chroma across the two split questions |
| `web` | “What is the current weather in Paris?” | SerpApi |
| `sql_web` | Ask for a SQL author and the latest official Python release notes | MySQL and SerpApi |
| `documents_web` | Ask for the PDF's SmartHome features and latest official Python release notes | Chroma and SerpApi |
| `all` | Ask for an SQL author, PDF facts, and latest official Python release notes | MySQL, Chroma, and SerpApi |
| `none` | “Hi” or “Thanks” | No retrieval tool |

The supplied CSV and PDFs have no single-topic gold question whose answer is shared by SQL and a PDF. The evaluation workbook's `both` cases therefore use separate SQL and document subquestions in one chat message. The current `none` response is an out-of-scope message rather than a conversational greeting.

## 6. Evaluation

Use [`results/rag_orchestrator_web_route_eval_qa.xlsx`](results/rag_orchestrator_web_route_eval_qa.xlsx) to evaluate all eight expected routes. It contains `Question`, `Expected answer`, `Expected source`, `Expected source file`, and `Expected page number` fields, plus instructions and route coverage. SQL-only, web-only, and no-retrieval rows leave the source file/page cells blank.

Run from the project root:

```powershell
python scripts/evaluate_ragas.py --input "results\rag_orchestrator_web_route_eval_qa.xlsx"
```

The evaluator calls the orchestrator, compares the router classification with the expected source, records tools/fallbacks, and scores factual correctness, context recall, and faithfulness with RAGAS. Retrieved contexts may include SQL rows, document chunks, and web snippets. The results workbook also reports whether every retained web-result URL appears in the answer. That is a citation-presence check; it does not certify factual correctness, page reliability, or freshness.

The evaluator leaves its input unchanged and writes a `*_ragas_results.xlsx` file beside it. It requires the relevant data sources to be configured and documents referenced by the sheet to be indexed. Each web-routed test can use a SerpApi search; repeated evaluation consumes quota. Weather and latest-release references are dynamic, so judge their answers against the result dates and links from that run. RAGAS scores are signals, not a guaranteed accuracy percentage.

## Main files

- `app.py` — Streamlit UI, document upload/indexing, and chat entry point.
- `config.py` — environment variables, model names, and project paths.
- `services/orchestrator.py` — source checks, route execution, fallbacks, synthesis, and result tracking.
- `services/query_router.py` — original SQL/document prompt and optional public-web intent prompt.
- `services/sql_service.py` — MySQL schema catalog, safe SQL generation/execution, retries, and answer synthesis.
- `services/document_processor.py` — PDF/DOCX/TXT extraction and text chunking.
- `services/vector_store.py` — persistent Chroma storage and vector/BM25 retrieval.
- `services/rag_chain.py` — question splitting, follow-up contextualization, and document-grounded answering.
- `services/web_search_service.py` — bounded SerpApi requests, safe URL filtering, logging, and result parsing.
- `scripts/evaluate_ragas.py` — route-aware RAGAS evaluation and web citation coverage.
