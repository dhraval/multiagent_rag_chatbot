
"""Evaluate orchestrated SQL/document/web answers and routing against an Excel gold set."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import re
import sys

from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill


# ---------------------------------------------------------
# PROJECT PATH AND IMPORTS
# ---------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from config import CHROMA_DIRECTORY, OPENAI_API_KEY, SERPAPI_API_KEY
from services.orchestrator import RAGOrchestrator
from services.sql_service import SQLService
from services.vector_store import VectorStoreService


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

EVALUATOR_MODEL = os.getenv(
    "RAGAS_EVAL_MODEL",
    "gpt-4o-mini",
)
EVALUATOR_MAX_TOKENS = int(os.getenv("RAGAS_EVAL_MAX_TOKENS", "4096"))

RESULTS_SHEET = "RAGAS Results"
SUMMARY_SHEET = "RAGAS Summary"

VALID_ROUTES = {
    "sql", "documents", "both", "web", "sql_web", "documents_web", "all", "none"
}


# ---------------------------------------------------------
# 1. EXCEL HELPERS
# ---------------------------------------------------------

def _normalize_header(value: object) -> str:
    return re.sub(
        r"[^a-z0-9]+",
        " ",
        str(value or "").casefold()
    ).strip()


def _cell_text(value: object) -> str:
    if value is None:
        return ""

    if isinstance(value, float) and value.is_integer():
        return str(int(value))

    return str(value).strip()


def _read_questions(workbook_path: Path) -> list[dict]:
    """
    Read evaluation questions from Excel.

    Expected columns:
        Question
        Expected answer
        Expected source / Expected route
        Expected source file
        Expected page number

    Expected source values:
        sql
        documents
        both
        web
        sql_web
        documents_web
        all
        none
    """

    workbook = load_workbook(
        workbook_path,
        read_only=True,
        data_only=True
    )

    sheet = workbook.active
    rows = sheet.iter_rows(values_only=True)

    headers = [
        _normalize_header(value)
        for value in next(rows, ())
    ]

    aliases = {
        "question": ("question", "user input"),

        "reference": (
            "expected answer",
            "reference",
            "ground truth"
        ),

        "route": (
            "expected source",
            "expected route",
            "expected tool"
        ),

        "files": (
            "expected pdf filename s",
            "expected invoice filename",
            "expected source file",
            "expected file",
            "source file",
            "pdf source"
        ),

        "page": (
            "expected pdf page s 1 based",
            "expected page number",
            "expected page",
            "page"
        ),
    }

    columns = {
        field: next(
            (
                headers.index(option)
                for option in options
                if option in headers
            ),
            None
        )
        for field, options in aliases.items()
    }

    # Backward compatibility for older RAG-only Excel files.
    # In those files, "Expected source" contains the PDF filename.
    if columns["files"] is None:
        columns["files"] = columns["route"]
        columns["route"] = None

    required = ("question", "reference", "files", "page")

    missing = [
        field
        for field in required
        if columns[field] is None
    ]

    if missing:
        workbook.close()

        raise ValueError(
            f"Workbook is missing required columns {missing}. "
            f"Found headers: {headers}"
        )

    questions = []

    for row in rows:

        question = (
            _cell_text(row[columns["question"]])
            if len(row) > columns["question"]
            else ""
        )

        if not question:
            continue

        route_value = (
            _cell_text(row[columns["route"]]).casefold()
            if columns["route"] is not None
            and len(row) > columns["route"]
            else ""
        )

        file_value = (
            _cell_text(row[columns["files"]])
            if columns["files"] is not None
            and len(row) > columns["files"]
            else ""
        )

        # Support legacy Excel files where Expected source
        # contains a filename instead of a route.
        if route_value not in VALID_ROUTES:

            if not file_value:
                file_value = route_value

            route_value = "documents" if file_value else ""

        if route_value and route_value not in VALID_ROUTES:
            workbook.close()

            raise ValueError(
                f"Invalid expected source '{route_value}' "
                f"for question: {question}. "
                "Use sql, documents, both, web, sql_web, documents_web, all, or none."
            )

        questions.append({
            "question": question,

            "reference": (
                _cell_text(row[columns["reference"]])
                if len(row) > columns["reference"]
                else ""
            ),

            "expected_route": route_value,

            "sources": [
                Path(source.strip()).name
                for source in file_value.split(";")
                if source.strip()
            ],

            "page": (
                _cell_text(row[columns["page"]])
                if len(row) > columns["page"]
                else ""
            ),
        })

    workbook.close()

    if not questions:
        raise ValueError(
            "No evaluation questions were found in the workbook."
        )

    missing_answers = [
        index
        for index, row in enumerate(questions, 1)
        if not row["reference"]
    ]

    if missing_answers:
        raise ValueError(
            f"Expected answers are missing from data rows: "
            f"{missing_answers}"
        )

    missing_routes = [
        index
        for index, row in enumerate(questions, 1)
        if not row["expected_route"]
    ]

    if missing_routes:
        raise ValueError(
            f"Expected source values are missing from data rows: "
            f"{missing_routes}"
        )

    return questions


# ---------------------------------------------------------
# 2. RETRIEVED DOCUMENT HELPERS
# ---------------------------------------------------------

def _page_number_for_report(metadata: dict) -> str:
    """
    Convert PyMuPDF's zero-based page metadata
    into a PDF's one-based page number.
    """

    page = metadata.get("page")

    try:
        return str(int(float(page)) + 1)

    except (TypeError, ValueError):
        return _cell_text(page)


def _source_page_hit(
    documents: list,
    expected_sources: list[str],
    expected_page: str
) -> bool | None:

    if not expected_sources or not expected_page:
        return None

    expected_sources = {
        Path(source).name.casefold()
        for source in expected_sources
    }

    try:
        expected_page = str(int(float(expected_page)))

    except (TypeError, ValueError):
        pass

    retrieved_sources = {
        Path(
            str(doc.metadata.get("source", ""))
        ).name.casefold()

        for doc in documents

        if _page_number_for_report(doc.metadata) == expected_page
    }

    return expected_sources.issubset(retrieved_sources)


# ---------------------------------------------------------
# 3. ROUTE EVALUATION
# ---------------------------------------------------------

def _actual_route(tool_calls: list[str]) -> str:

    called = set(tool_calls)

    if "all" in called:
        return "all"
    if "sql_web" in called:
        return "sql_web"
    if "documents_web" in called:
        return "documents_web"
    if "web" in called and {"sql", "documents"}.issubset(called):
        return "all"
    if "web" in called and "sql" in called:
        return "sql_web"
    if "web" in called and "documents" in called:
        return "documents_web"
    if called == {"web"}:
        return "web"

    if "both" in called or {"sql", "documents"}.issubset(called):
        return "both"

    if "sql" in called:
        return "sql"

    if "documents" in called:
        return "documents"

    return "none"


# ---------------------------------------------------------
# 4. METRIC HELPERS
# ---------------------------------------------------------

def _mean(rows: list[dict], key: str) -> float | None:

    values = [
        row[key]
        for row in rows
        if isinstance(row.get(key), (int, float))
    ]

    return (
        sum(values) / len(values)
        if values
        else None
    )


def _mean_bool(values: list[bool | None]) -> float | None:

    present = [
        value
        for value in values
        if value is not None
    ]

    return (
        sum(present) / len(present)
        if present
        else None
    )


# ---------------------------------------------------------
# 5. WRITE RESULTS TO EXCEL
# ---------------------------------------------------------

def _write_results(
    input_path: Path,
    output_path: Path,
    rows: list[dict],
    model: str
) -> None:

    workbook = load_workbook(input_path)

    # Remove previous evaluation sheets if they exist.
    for sheet_name in (RESULTS_SHEET, SUMMARY_SHEET):

        if sheet_name in workbook.sheetnames:
            del workbook[sheet_name]

    # -----------------------------------------------------
    # RESULTS SHEET
    # -----------------------------------------------------

    results = workbook.create_sheet(RESULTS_SHEET)

    results.append([
        "Question",
        "Expected answer",
        "Chatbot answer",
        "Expected source",
        "Classifier route",
        "Tools called",
        "Route correct",
        "Expected files",
        "Expected page",
        "Retrieved sources",
        "Retrieved pages",
        "Expected file/page retrieved",
        "Context recall",
        "Faithfulness",
        "Factual correctness",
        "Web citations present",
        "SQL queries",
        "Evaluation error",
    ])

    for cell in results[1]:
        cell.font = Font(
            bold=True,
            color="FFFFFF"
        )

        cell.fill = PatternFill(
            "solid",
            fgColor="1F4E78"
        )

    for row in rows:

        results.append([
            row["question"],
            row["reference"],
            row["response"],
            row["expected_route"],
            row["actual_route"],
            row["actual_tools"],

            (
                "Yes"
                if row["route_correct"] is True
                else "No"
                if row["route_correct"] is False
                else "N/A"
            ),

            "; ".join(row["sources"]),
            row["page"],
            row["retrieved_sources"],
            row["retrieved_pages"],

            (
                "Yes"
                if row["source_page_hit"] is True
                else "No"
                if row["source_page_hit"] is False
                else "N/A"
            ),

            row["context_recall"],
            row["faithfulness"],
            row["factual_correctness"],
            (
                "Yes" if row["web_citations_present"] is True
                else "No" if row["web_citations_present"] is False
                else "N/A"
            ),
            "; ".join(row["sql_queries"]),
            row["error"],
        ])

    results.freeze_panes = "A2"
    results.auto_filter.ref = results.dimensions

    widths = [
        55, 45, 55, 18, 18, 24, 14, 32, 14,
        42, 18, 28, 24, 26, 22, 50, 45
    ]

    for index, width in enumerate(widths, 1):
        results.column_dimensions[
            chr(64 + index)
        ].width = width

    for row in results.iter_rows(min_row=2):

        for cell in row:
            cell.alignment = Alignment(
                wrap_text=True,
                vertical="top"
            )

    # -----------------------------------------------------
    # SUMMARY SHEET
    # -----------------------------------------------------

    summary = workbook.create_sheet(
        SUMMARY_SHEET,
        0
    )

    summary.append([
        "Metric",
        "Score",
        "Meaning"
    ])

    route_rows = [
        row
        for row in rows
        if row["route_correct"] is not None
    ]

    factual_scores = [
        row["factual_correctness"]
        for row in rows
        if isinstance(
            row["factual_correctness"],
            (int, float)
        )
    ]

    web_rows = [
        row for row in rows
        if row["web_citations_present"] is not None
    ]

    # Context metrics use both retrieved SQL rows and document chunks.
    context_rows = [
        row
        for row in rows
        if row["context_recall"] is not None
    ]

    summary_rows = [

        (
            "Route accuracy",

            (
                sum(
                    row["route_correct"]
                    for row in route_rows
                ) / len(route_rows)
                if route_rows
                else None
            ),

            "Expected source compared with the router's classification; "
            "the separate Tools called column shows fallbacks and multi-source execution"
        ),

        (
            "Factual correctness",

            (
                sum(factual_scores) / len(factual_scores)
                if factual_scores
                else None
            ),

            "RAGAS comparison of chatbot answers with "
            "expected answers, across all routes"
        ),

        (
            "Web citation coverage",
            _mean_bool([row["web_citations_present"] for row in web_rows]),
            "Share of web-routed answers that include every retained result URL. "
            "This checks citation presence, not source reliability or factual accuracy."
        ),

        (
            "Context recall",
            _mean(context_rows, "context_recall"),

            "RAGAS context recall using retrieved SQL rows and/or document chunks; "
            "empty retrievals are counted as zero"
        ),

        (
            "Faithfulness",
            _mean(context_rows, "faithfulness"),

            "RAGAS faithfulness against all retrieved evidence; "
            "empty retrievals are counted as zero"
        ),

        (
            "Expected file/page hit rate",

            _mean_bool([
                row["source_page_hit"]
                for row in rows
            ]),

            "Expected document filename and page were "
            "among retrieved document chunks"
        ),

        (
            "Questions",
            len(rows),
            "Rows evaluated through RAGOrchestrator"
        ),

        (
            "Judge model",
            model,
            "Set RAGAS_EVAL_MODEL to change it"
        ),

        (
            "Metric range",
            "0 to 1",
            "Higher is better; evaluation scores are "
            "not guaranteed accuracy"
        ),
    ]

    for line in summary_rows:
        summary.append(list(line))

    for cell in summary[1]:
        cell.font = Font(
            bold=True,
            color="FFFFFF"
        )

        cell.fill = PatternFill(
            "solid",
            fgColor="1F4E78"
        )

    summary.column_dimensions["A"].width = 32
    summary.column_dimensions["B"].width = 22
    summary.column_dimensions["C"].width = 105

    for row_number in (2, 3, 4, 5, 6, 7):
        summary.cell(
            row_number,
            2
        ).number_format = "0.0%"

    for row in summary.iter_rows():

        for cell in row:
            cell.alignment = Alignment(
                wrap_text=True,
                vertical="top"
            )

    # Save output workbook.
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    workbook.save(output_path)
    workbook.close()


# ---------------------------------------------------------
# 6. RAGAS EVALUATION
# ---------------------------------------------------------

async def _score_rows(
    rows: list[dict],
    judge_llm,
    orchestrator: RAGOrchestrator
) -> list[dict]:

    from ragas.metrics.collections import (
        ContextRecall,
        Faithfulness,
        FactualCorrectness
    )

    context_recall = ContextRecall(
        llm=judge_llm
    )

    faithfulness = Faithfulness(
        llm=judge_llm
    )

    factual_correctness = FactualCorrectness(
        llm=judge_llm,
        mode="f1"
    )

    for index, row in enumerate(rows, 1):

        row.update({

            "response": "",

            "actual_route": "none",

            "actual_tools": "none",

            "route_correct": None,

            "retrieved_contexts": [],

            "retrieved_sources": "",

            "retrieved_pages": "",

            "source_page_hit": None,

            "context_recall": None,

            "faithfulness": None,

            "factual_correctness": None,

            "web_citations_present": (
                False
                if row["expected_route"] in {"web", "sql_web", "documents_web", "all"}
                else None
            ),

            "sql_queries": [],

            "error": "",
        })

        try:

            # -------------------------------------------------
            # A. GET ANSWER FROM UPDATED ORCHESTRATOR
            # -------------------------------------------------

            with redirect_stdout(io.StringIO()):

                answer, sources, sql_queries = orchestrator.answer(
                    row["question"]
                )

            row["response"] = answer

            row["sql_queries"] = sql_queries

            # -------------------------------------------------
            # B. ROUTE EVALUATION
            # -------------------------------------------------

            classified_routes = [
                item.get("classifier_route", item.get("route", "none"))
                for item in orchestrator.last_route_decisions
            ]
            row["actual_route"] = _actual_route(
                classified_routes or orchestrator.last_tool_calls
            )
            row["actual_tools"] = _actual_route(orchestrator.last_tool_calls)

            if row["expected_route"] in {"web", "sql_web", "documents_web", "all"}:
                web_urls = [
                    str(item.get("url", ""))
                    for item in orchestrator.last_web_results
                    if item.get("url")
                ]
                row["web_citations_present"] = bool(web_urls) and all(
                    url in answer for url in web_urls
                )

            row["route_correct"] = (
                row["actual_route"] == row["expected_route"]
            )

            # -------------------------------------------------
            # C. GET RETRIEVED DOCUMENTS
            # -------------------------------------------------

            # Updated orchestrator stores all retrieved chunks
            # in its own last_retrieved_documents attribute.
            documents = orchestrator.last_retrieved_documents

            document_contexts = [
                doc.page_content
                for doc in documents
            ]
            sql_contexts = [
                "MySQL row: " + json.dumps(sql_row, ensure_ascii=False, default=str)
                for sql_row in orchestrator.last_sql_rows
            ]
            web_contexts = [
                "Web search result: " + json.dumps(item, ensure_ascii=False, default=str)
                for item in orchestrator.last_web_results
            ]
            row["retrieved_contexts"] = document_contexts + sql_contexts + web_contexts

            row["retrieved_sources"] = ", ".join(
                dict.fromkeys(
                    [str(source) for source in sources]
                    + [str(doc.metadata.get("source", "Unknown")) for doc in documents]
                    + [str(item.get("url", "")) for item in orchestrator.last_web_results]
                )
            )

            row["retrieved_pages"] = ", ".join(
                dict.fromkeys(
                    _page_number_for_report(doc.metadata)
                    for doc in documents
                    if doc.metadata.get("page") is not None
                )
            )

            # -------------------------------------------------
            # D. EXPECTED FILE AND PAGE HIT
            # -------------------------------------------------

            row["source_page_hit"] = _source_page_hit(
                documents,
                row["sources"],
                row["page"]
            )

            # -------------------------------------------------
            # E. RAGAS METRICS
            # -------------------------------------------------

            # Factual correctness is evaluated for all routes.
            scores = [
                factual_correctness.ascore(
                    response=answer,
                    reference=row["reference"]
                )
            ]

            if row["retrieved_contexts"]:

                scores.extend([

                    context_recall.ascore(
                        user_input=row["question"],
                        reference=row["reference"],
                        retrieved_contexts=row["retrieved_contexts"]
                    ),

                    faithfulness.ascore(
                        user_input=row["question"],
                        response=answer,
                        retrieved_contexts=row["retrieved_contexts"]
                    ),
                ])

            evaluated = await asyncio.gather(*scores)

            # Factual correctness score.
            row["factual_correctness"] = float(
                evaluated[0].value
            )

            if row["retrieved_contexts"]:

                row["context_recall"] = float(
                    evaluated[1].value
                )

                row["faithfulness"] = float(
                    evaluated[2].value
                )
            else:
                # Keep failed retrievals in the averages instead of silently
                # excluding them and inflating context quality scores.
                row["context_recall"] = 0.0
                row["faithfulness"] = 0.0

        except Exception as exc:

            row["error"] = (
                f"{type(exc).__name__}: {exc}"
            )

        print(
            f"Evaluated {index}/{len(rows)}: "
            f"{row['question'][:90]}"
        )

    return rows


# ---------------------------------------------------------
# 7. MAIN FUNCTION
# ---------------------------------------------------------

def main() -> None:

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to the evaluation .xlsx file"
    )

    parser.add_argument(
        "--output",
        type=Path,
        help="Output workbook path (defaults beside input)"
    )

    parser.add_argument(
        "--judge-model",
        default=EVALUATOR_MODEL,
        help="RAGAS evaluator model"
    )

    parser.add_argument(
        "--judge-max-tokens",
        type=int,
        default=EVALUATOR_MAX_TOKENS,
        help="Maximum output tokens per RAGAS judge call",
    )

    args = parser.parse_args()

    # -----------------------------------------------------
    # A. VALIDATE INPUT FILE
    # -----------------------------------------------------

    input_path = args.input.expanduser().resolve()

    if not input_path.is_file():
        parser.error(
            f"Evaluation workbook not found: {input_path}"
        )

    output_path = (
        args.output.expanduser().resolve()
        if args.output
        else input_path.with_name(
            f"{input_path.stem}_ragas_results.xlsx"
        )
    )

    if output_path == input_path:
        parser.error(
            "Output path must differ from the input workbook "
            "so the original stays unchanged."
        )

    # -----------------------------------------------------
    # B. VALIDATE OPENAI API KEY
    # -----------------------------------------------------

    if not OPENAI_API_KEY:
        parser.error(
            "OPENAI_API_KEY is missing. Add it to your .env file."
        )

    # -----------------------------------------------------
    # C. READ EXCEL QUESTIONS
    # -----------------------------------------------------

    try:

        rows = _read_questions(input_path)

    except ValueError as exc:

        parser.error(str(exc))

    # -----------------------------------------------------
    # D. CHECK SQL CONFIGURATION
    # -----------------------------------------------------

    needs_sql = any(
        row["expected_route"] in {"sql", "both", "sql_web", "all"}
        for row in rows
    )

    sql_service = SQLService()

    if needs_sql and not sql_service.configured:

        parser.error(
            "This sheet includes SQL/both routes, "
            "but MySQL is not configured in .env."
        )

    needs_web = any(
        row["expected_route"] in {"web", "sql_web", "documents_web", "all"}
        for row in rows
    )
    if needs_web and not SERPAPI_API_KEY:
        parser.error(
            "This sheet includes web routes, but SERPAPI_API_KEY is not configured in .env."
        )

    # -----------------------------------------------------
    # E. CHECK CHROMA INDEXED DOCUMENTS
    # -----------------------------------------------------

    store = VectorStoreService(
        directory=CHROMA_DIRECTORY
    )

    indexed_names = {
        record["name"]
        for record in store.indexed_documents().values()
    }

    expected_sources = {
        source
        for row in rows
        for source in row["sources"]
    }

    missing_sources = sorted(
        expected_sources - indexed_names
    )

    if missing_sources:

        parser.error(
            "Index these expected source files before evaluation: "
            + ", ".join(missing_sources)
        )

    # -----------------------------------------------------
    # F. INITIALIZE RAGAS JUDGE
    # -----------------------------------------------------

    from openai import AsyncOpenAI
    from ragas.llms import llm_factory

    judge_client = AsyncOpenAI(
        api_key=OPENAI_API_KEY
    )

    judge_llm = llm_factory(
        args.judge_model,
        client=judge_client,
        max_tokens=args.judge_max_tokens,
    )

    # -----------------------------------------------------
    # G. INITIALIZE UPDATED ORCHESTRATOR
    # -----------------------------------------------------

    # Your updated RAGOrchestrator initializes:
    #   - VectorStoreService
    #   - RAGService
    #   - SQLService
    # internally.
    #
    # Therefore, do not pass store, sql_service, or top_k.

    orchestrator = RAGOrchestrator()

    # -----------------------------------------------------
    # H. RUN EVALUATION
    # -----------------------------------------------------

    print(
        f"Running {len(rows)} questions through the "
        f"orchestrator with RAGAS judge model "
        f"{args.judge_model}..."
    )

    evaluated_rows = asyncio.run(
        _score_rows(
            rows,
            judge_llm,
            orchestrator
        )
    )

    # -----------------------------------------------------
    # I. SAVE RESULTS
    # -----------------------------------------------------

    _write_results(
        input_path,
        output_path,
        evaluated_rows,
        args.judge_model
    )

    print("\nEvaluation completed successfully.")

    print(
        f"Results saved to: {output_path}"
    )

    print(
        "Route accuracy compares expected_source with the router's classification; "
        "Tools called shows actual execution and fallback tools."
    )

    print(
        "Context recall and faithfulness use SQL rows and document chunks; "
        "questions with no retrieved evidence receive zero for these metrics."
    )

    print(
        f"RAGAS judge model: {args.judge_model}"
    )


# ---------------------------------------------------------
# 8. ENTRY POINT
# ---------------------------------------------------------

if __name__ == "__main__":
    main()
