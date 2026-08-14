import json
import os
import re
import sqlite3
import unicodedata
from datetime import datetime
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image
from rapidfuzz import fuzz

from google import genai
from google.genai import types


# ============================================================
# CONFIGURATION
# ============================================================

APP_TITLE = "📚 Library Book Finder"

DATABASE_FILE = Path("library.db")
SHELVES_DIR = Path("shelves")

SHELVES_DIR.mkdir(parents=True, exist_ok=True)

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.6-flash",
)

SEMANTIC_MODEL_NAME = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)


# ============================================================
# STREAMLIT
# ============================================================

st.set_page_config(
    page_title="Library Book Finder",
    page_icon="📚",
    layout="wide",
)

st.title(APP_TITLE)


# ============================================================
# DATABASE
# ============================================================

def get_connection():
    connection = sqlite3.connect(
        DATABASE_FILE,
        timeout=30,
    )

    connection.row_factory = sqlite3.Row

    return connection


def initialize_database():
    connection = get_connection()

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS books (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            shelf TEXT NOT NULL,
            title TEXT NOT NULL,
            author TEXT,
            publisher TEXT,
            language TEXT,
            confidence REAL,
            position INTEGER,
            image TEXT,
            updated_at TEXT NOT NULL
        )
        """
    )

    columns = connection.execute(
        "PRAGMA table_info(books)"
    ).fetchall()

    column_names = {
        row["name"]
        for row in columns
    }

    if "publisher" not in column_names:
        connection.execute(
            "ALTER TABLE books ADD COLUMN publisher TEXT"
        )

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS embeddings (
            book_id INTEGER PRIMARY KEY,
            source_text TEXT NOT NULL,
            embedding BLOB NOT NULL,
            FOREIGN KEY(book_id)
                REFERENCES books(id)
                ON DELETE CASCADE
        )
        """
    )

    # --------------------------------------------------------
    # NEW:
    # Store books Gemini could not fully identify.
    # --------------------------------------------------------

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS scan_issues (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            shelf TEXT NOT NULL,
            image TEXT,
            partial_text TEXT,
            reason TEXT,
            position INTEGER,
            raw_response TEXT,
            updated_at TEXT NOT NULL
        )
        """
    )

    connection.commit()
    connection.close()


initialize_database()


# ============================================================
# GENERAL HELPERS
# ============================================================

def current_timestamp():
    return (
        datetime.now()
        .astimezone()
        .isoformat(timespec="seconds")
    )


def clean_string(value):
    if value is None:
        return ""

    return str(value).strip()


# ============================================================
# ARABIC + ENGLISH NORMALIZATION
# ============================================================

ARABIC_DIACRITICS = re.compile(
    r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]"
)

ARABIC_TRANSLATION = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",

        "ى": "ي",
        "ئ": "ي",

        "ؤ": "و",

        "ـ": "",

        "ﻻ": "لا",
        "ﻷ": "لا",
        "ﻹ": "لا",
        "ﻵ": "لا",
    }
)


def remove_latin_accents(text):
    normalized = unicodedata.normalize(
        "NFKD",
        text,
    )

    return "".join(
        character
        for character in normalized
        if not unicodedata.combining(character)
    )


def normalize_text(text):
    if not text:
        return ""

    text = str(text).strip()

    text = remove_latin_accents(text)

    text = ARABIC_DIACRITICS.sub(
        "",
        text,
    )

    text = text.translate(
        ARABIC_TRANSLATION
    )

    text = text.lower()

    text = text.replace(
        "’",
        "'",
    )

    text = text.replace(
        "‘",
        "'",
    )

    text = text.replace(
        "–",
        "-",
    )

    text = text.replace(
        "—",
        "-",
    )

    text = re.sub(
        r"[^\w\u0600-\u06FF]+",
        " ",
        text,
        flags=re.UNICODE,
    )

    text = " ".join(
        text.split()
    )

    return text.strip()


def compact_text(text):
    normalized = normalize_text(
        text
    )

    return re.sub(
        r"[\s_-]+",
        "",
        normalized,
    )


def tokenize(text):
    normalized = normalize_text(
        text
    )

    if not normalized:
        return []

    return normalized.split()


# ============================================================
# SEARCH SCORING
# ============================================================

def fuzzy_field_score(
    query,
    field,
):
    if not field:
        return 0.0

    q = normalize_text(query)
    f = normalize_text(field)

    if not q or not f:
        return 0.0

    if q == f:
        return 100.0

    if q in f:
        return 98.0

    qc = compact_text(query)
    fc = compact_text(field)

    if qc and qc in fc:
        return 97.0

    query_tokens = tokenize(query)
    field_tokens = tokenize(field)

    best_word_score = 0.0

    for query_token in query_tokens:
        for field_token in field_tokens:

            score = fuzz.ratio(
                query_token,
                field_token,
            )

            best_word_score = max(
                best_word_score,
                score,
            )

    whole_scores = [
        fuzz.ratio(q, f),
        fuzz.partial_ratio(q, f),
        fuzz.token_set_ratio(q, f),
        fuzz.WRatio(q, f),
    ]

    best = max(
        [best_word_score] + whole_scores
    )

    return float(best)


def lexical_scores(
    query,
    title,
    author,
    publisher,
):
    title_score = fuzzy_field_score(
        query,
        title,
    )

    author_score = fuzzy_field_score(
        query,
        author,
    )

    publisher_score = fuzzy_field_score(
        query,
        publisher,
    )

    return (
        title_score,
        author_score,
        publisher_score,
    )


def multi_field_lexical_score(
    query,
    title,
    author,
    publisher,
):
    query_tokens = tokenize(
        query
    )

    if not query_tokens:
        return 0.0

    per_token = []

    for token in query_tokens:

        best = max(
            fuzzy_field_score(
                token,
                title,
            ),
            fuzzy_field_score(
                token,
                author,
            ) * 0.92,
            fuzzy_field_score(
                token,
                publisher,
            ) * 0.90,
        )

        per_token.append(
            best
        )

    if not per_token:
        return 0.0

    return float(
        sum(per_token) / len(per_token)
    )


def has_real_textual_match(
    query,
    title,
    author,
    publisher,
):
    q = normalize_text(query)

    if not q:
        return False

    fields = [
        normalize_text(title),
        normalize_text(author),
        normalize_text(publisher),
    ]

    fields = [
        field
        for field in fields
        if field
    ]

    if not fields:
        return False

    for field in fields:

        if q in field:
            return True

        qc = compact_text(q)
        fc = compact_text(field)

        if qc and qc in fc:
            return True

    query_tokens = tokenize(q)

    if not query_tokens:
        return False

    for token in query_tokens:

        for field in fields:

            if token in field:
                return True

            for field_token in tokenize(
                field
            ):

                if fuzz.ratio(
                    token,
                    field_token,
                ) >= 82:
                    return True

    return False


# ============================================================
# EXACT TITLE DETECTION
# ============================================================

def exact_title_match(
    query,
    title,
):
    """
    TRUE only when the search query is essentially
    the same as the stored title.

    This prevents:

        DEVELOPING KHUSHU' IN THE PRAYER

    from showing:

        INNER DIMENSIONS OF THE PRAYER
        HUMILITY IN PRAYER
        etc.

    when the exact title exists.
    """

    q = normalize_text(query)
    t = normalize_text(title)

    if not q or not t:
        return False

    if q == t:
        return True

    if compact_text(q) == compact_text(t):
        return True

    return False


# ============================================================
# SEMANTIC MODEL
# ============================================================

@st.cache_resource(
    show_spinner=(
        "Loading multilingual semantic search model..."
    )
)
def load_semantic_model():

    from sentence_transformers import (
        SentenceTransformer,
    )

    return SentenceTransformer(
        SEMANTIC_MODEL_NAME
    )


def get_semantic_model_safe():

    try:
        return load_semantic_model()

    except Exception:

        return None


def book_source_text(
    title,
    author,
    publisher,
):
    parts = []

    if title:
        parts.append(
            f"Title: {title}"
        )

    if author:
        parts.append(
            f"Author: {author}"
        )

    if publisher:
        parts.append(
            f"Publisher: {publisher}"
        )

    return " | ".join(parts)


def encode_text(
    model,
    text,
):
    vector = model.encode(
        [text],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )[0]

    return np.asarray(
        vector,
        dtype=np.float32,
    )


def embedding_to_blob(vector):
    return vector.astype(
        np.float32
    ).tobytes()


def blob_to_embedding(blob):
    return np.frombuffer(
        blob,
        dtype=np.float32,
    )


# ============================================================
# EMBEDDINGS DATABASE
# ============================================================

def save_book_embedding(
    connection,
    book_id,
    source_text,
    vector,
):
    connection.execute(
        """
        INSERT INTO embeddings (
            book_id,
            source_text,
            embedding
        )
        VALUES (?, ?, ?)
        ON CONFLICT(book_id)
        DO UPDATE SET
            source_text = excluded.source_text,
            embedding = excluded.embedding
        """,
        (
            book_id,
            source_text,
            embedding_to_blob(vector),
        ),
    )


def update_embeddings_for_books(
    book_ids,
):
    if not book_ids:
        return False

    model = get_semantic_model_safe()

    if model is None:
        return False

    connection = get_connection()

    try:

        for book_id in book_ids:

            row = connection.execute(
                """
                SELECT
                    title,
                    author,
                    publisher
                FROM books
                WHERE id = ?
                """,
                (book_id,),
            ).fetchone()

            if row is None:
                continue

            source_text = book_source_text(
                row["title"],
                row["author"],
                row["publisher"],
            )

            if not source_text:
                continue

            existing = connection.execute(
                """
                SELECT source_text
                FROM embeddings
                WHERE book_id = ?
                """,
                (book_id,),
            ).fetchone()

            if (
                existing is not None
                and existing["source_text"]
                == source_text
            ):
                continue

            vector = encode_text(
                model,
                source_text,
            )

            save_book_embedding(
                connection,
                book_id,
                source_text,
                vector,
            )

        connection.commit()

        return True

    except Exception:

        connection.rollback()

        return False

    finally:

        connection.close()


# ============================================================
# SAVE SCAN ISSUES
# ============================================================

def delete_scan_issues_for_shelf(
    connection,
    shelf,
):
    connection.execute(
        """
        DELETE FROM scan_issues
        WHERE shelf = ?
        """,
        (shelf,),
    )


def save_scan_issue(
    shelf,
    image,
    partial_text,
    reason,
    position=None,
    raw_response="",
):
    connection = get_connection()

    try:

        connection.execute(
            """
            INSERT INTO scan_issues (
                shelf,
                image,
                partial_text,
                reason,
                position,
                raw_response,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                shelf,
                image,
                partial_text,
                reason,
                position,
                raw_response,
                current_timestamp(),
            ),
        )

        connection.commit()

    finally:

        connection.close()


def get_scan_issues():
    connection = get_connection()

    rows = connection.execute(
        """
        SELECT *
        FROM scan_issues
        ORDER BY
            shelf,
            position,
            id
        """
    ).fetchall()

    connection.close()

    return rows


# ============================================================
# SQLITE BOOK OPERATIONS
# ============================================================

def save_books_to_database(
    shelf,
    books,
    image_filename,
):
    connection = get_connection()

    inserted_ids = []

    try:

        old_rows = connection.execute(
            """
            SELECT id
            FROM books
            WHERE shelf = ?
            """,
            (shelf,),
        ).fetchall()

        old_ids = [
            row["id"]
            for row in old_rows
        ]

        if old_ids:

            placeholders = ",".join(
                "?"
                for _ in old_ids
            )

            connection.execute(
                f"""
                DELETE FROM embeddings
                WHERE book_id IN ({placeholders})
                """,
                old_ids,
            )

        connection.execute(
            """
            DELETE FROM books
            WHERE shelf = ?
            """,
            (shelf,),
        )

        # Remove old scan errors for this shelf.
        delete_scan_issues_for_shelf(
            connection,
            shelf,
        )

        timestamp = current_timestamp()

        for book in books:

            if not isinstance(
                book,
                dict,
            ):
                continue

            title = clean_string(
                book.get("title")
            )

            if not title:
                continue

            author = clean_string(
                book.get("author")
            )

            publisher = clean_string(
                book.get("publisher")
            )

            language = clean_string(
                book.get("language")
            )

            try:
                confidence = float(
                    book.get(
                        "confidence",
                        0,
                    )
                )

            except (
                TypeError,
                ValueError,
            ):
                confidence = 0.0

            try:

                position = int(
                    book.get(
                        "position"
                    )
                )

            except (
                TypeError,
                ValueError,
            ):
                position = None

            cursor = connection.execute(
                """
                INSERT INTO books (
                    shelf,
                    title,
                    author,
                    publisher,
                    language,
                    confidence,
                    position,
                    image,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    shelf,
                    title,
                    author,
                    publisher,
                    language,
                    confidence,
                    position,
                    image_filename,
                    timestamp,
                ),
            )

            inserted_ids.append(
                cursor.lastrowid
            )

        connection.commit()

    except Exception:

        connection.rollback()

        raise

    finally:

        connection.close()

    update_embeddings_for_books(
        inserted_ids
    )

    return inserted_ids


# ============================================================
# GEMINI
# ============================================================

def analyze_shelf_with_gemini(
    image_path,
    api_key,
):
    client = genai.Client(
        api_key=api_key
    )

    prompt = """
You are reading a photograph of a library shelf.

Identify INDIVIDUAL BOOKS that are visibly present.

Read book spines from LEFT TO RIGHT.

IMPORTANT:

- Read every visible book spine.
- Support Arabic and English.
- Preserve Arabic exactly as visible where possible.
- Preserve English exactly as visible where possible.
- Do not translate Arabic.
- Do not invent titles.
- Do not guess unreadable text.
- Ignore objects that are not books.
- Author only if visibly readable.
- Publisher only if visibly readable.
- NEVER guess a publisher from outside knowledge.
- Confidence must reflect actual visibility.
- Give approximate horizontal position from left to right.
- Do not claim pixel-level position.

VERY IMPORTANT:

If you can see a book but cannot completely read its title,
DO NOT simply ignore the book.

Instead create an item with:

"status": "partial"

and put whatever words/letters you can actually read into:

"partial_text"

Examples:

"partial_text": "DEVELOPING KHUSHU"
"partial_text": "DAR AS-SUNNAH"
"partial_text": "HUMILITY PR..."
"partial_text": "تاريخ الاس..."

Do NOT invent the missing words.

If a book is visible but completely unreadable:

"status": "unreadable"

"partial_text": ""

Still give its approximate position.

For a normally identified book:

"status": "detected"

For detected books:

- title must contain the readable title.
- author only if visible.
- publisher only if visible.
- language if visible/inferable from the actual text.
- confidence from 0 to 1.
- position from left to right.

Return ONLY a JSON array.

Required format:

[
    {
        "status": "detected",
        "title": "Journey of World",
        "partial_text": "",
        "author": "Example Author",
        "publisher": "IIPH",
        "language": "English",
        "confidence": 0.95,
        "position": 5,
        "reason": ""
    },
    {
        "status": "partial",
        "title": "",
        "partial_text": "DEVELOPING KHUSHU",
        "author": "",
        "publisher": "DAR AS-SUNNAH",
        "language": "English",
        "confidence": 0.45,
        "position": 6,
        "reason": "Title partly hidden"
    }
]

Do not include Markdown.
Do not include explanations.
Do not include commentary outside the JSON array.
"""

    suffix = (
        Path(image_path)
        .suffix
        .lower()
    )

    mime_types = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
    }

    mime_type = mime_types.get(
        suffix,
        "image/jpeg",
    )

    with open(
        image_path,
        "rb",
    ) as image_file:

        image_bytes = image_file.read()

    image_part = types.Part.from_bytes(
        data=image_bytes,
        mime_type=mime_type,
    )

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=[
            image_part,
            prompt,
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.1,
        ),
    )

    return response.text


# ============================================================
# GEMINI JSON PARSER
# ============================================================

def parse_gemini_json(
    raw_text,
):
    text = raw_text.strip()

    if text.startswith(
        "```"
    ):

        lines = text.splitlines()

        if lines:
            lines = lines[1:]

        if (
            lines
            and lines[-1].strip()
            == "```"
        ):
            lines = lines[:-1]

        text = "\n".join(
            lines
        ).strip()

        if text.lower().startswith(
            "json"
        ):
            text = text[4:].strip()

    data = json.loads(
        text
    )

    if not isinstance(
        data,
        list,
    ):
        raise ValueError(
            "Gemini returned JSON, but it was not a list."
        )

    return data


def clean_gemini_books(
    books,
):
    cleaned = []

    for book in books:

        if not isinstance(
            book,
            dict,
        ):
            continue

        status = clean_string(
            book.get(
                "status",
                "detected",
            )
        ).lower()

        if status not in {
            "detected",
            "partial",
            "unreadable",
        }:
            status = "detected"

        title = clean_string(
            book.get(
                "title"
            )
        )

        partial_text = clean_string(
            book.get(
                "partial_text"
            )
        )

        author = clean_string(
            book.get(
                "author"
            )
        )

        publisher = clean_string(
            book.get(
                "publisher"
            )
        )

        language = clean_string(
            book.get(
                "language"
            )
        )

        reason = clean_string(
            book.get(
                "reason"
            )
        )

        try:
            confidence = float(
                book.get(
                    "confidence",
                    0,
                )
            )

        except (
            TypeError,
            ValueError,
        ):
            confidence = 0.0

        try:
            position = int(
                book.get(
                    "position"
                )
            )

        except (
            TypeError,
            ValueError,
        ):
            position = None

        cleaned.append(
            {
                "status": status,
                "title": title,
                "partial_text": partial_text,
                "author": author,
                "publisher": publisher,
                "language": language,
                "confidence": confidence,
                "position": position,
                "reason": reason,
            }
        )

    return cleaned


# ============================================================
# SHELF NAME
# ============================================================

SHELF_FILENAME_PATTERN = re.compile(
    r"^(SHELF-\d+).(jpg|jpeg|png)$",
    re.IGNORECASE,
)


def shelf_from_filename(
    filename,
):
    match = SHELF_FILENAME_PATTERN.match(
        filename
    )

    if not match:
        return None

    return match.group(
        1
    ).upper()


def normalize_shelf_name(
    shelf,
):
    shelf = shelf.strip().upper()

    if not shelf:
        return ""

    if shelf.startswith(
        "SHELF-"
    ):
        return shelf

    return f"SHELF-{shelf}"


# ============================================================
# SEARCH
# ============================================================

def cosine_similarity(
    a,
    b,
):
    denominator = (
        np.linalg.norm(a)
        * np.linalg.norm(b)
    )

    if denominator == 0:
        return 0.0

    return float(
        np.dot(a, b)
        / denominator
    )


def calculate_result(
    query,
    row,
    semantic_score,
):
    title = row["title"] or ""
    author = row["author"] or ""
    publisher = row["publisher"] or ""

    title_score, author_score, publisher_score = (
        lexical_scores(
            query,
            title,
            author,
            publisher,
        )
    )

    multi_score = (
        multi_field_lexical_score(
            query,
            title,
            author,
            publisher,
        )
    )

    lexical_score = max(
        title_score,
        author_score * 0.94,
        publisher_score * 0.92,
        multi_score,
    )

    query_tokens = tokenize(
        query
    )

    short_query = (
        len(query_tokens) <= 2
    )

    if lexical_score >= 98:

        final_score = (
            0.85 * lexical_score
            + 0.15 * semantic_score
        )

        reason = (
            "Exact or substring match"
        )

    elif lexical_score >= 88:

        final_score = (
            0.75 * lexical_score
            + 0.25 * semantic_score
        )

        reason = "Strong fuzzy/text match"

    elif lexical_score >= 72:

        final_score = (
            0.65 * lexical_score
            + 0.35 * semantic_score
        )

        reason = "Fuzzy match"

    else:

        if short_query:

            final_score = lexical_score

            reason = "Weak text match"

        else:

            final_score = (
                0.45 * lexical_score
                + 0.55 * semantic_score
            )

            reason = "Text + semantic match"

    return {
        "title_score": round(
            title_score,
            1,
        ),
        "author_score": round(
            author_score,
            1,
        ),
        "publisher_score": round(
            publisher_score,
            1,
        ),
        "lexical_score": round(
            lexical_score,
            1,
        ),
        "semantic_score": round(
            semantic_score,
            1,
        ),
        "final_score": round(
            min(
                final_score,
                100,
            ),
            1,
        ),
        "reason": reason,
    }


def search_books(
    query,
):
    query = query.strip()

    if not query:
        return []

    connection = get_connection()

    rows = connection.execute(
        """
        SELECT
            b.*,
            e.embedding
        FROM books b
        LEFT JOIN embeddings e
            ON e.book_id = b.id
        """
    ).fetchall()

    connection.close()

    if not rows:
        return []

    # ========================================================
    # FIRST:
    # Exact title match.
    #
    # If found, ONLY return exact title.
    # ========================================================

    exact_results = []

    for row in rows:

        if exact_title_match(
            query,
            row["title"],
        ):

            exact_results.append(
                {
                    "id": row["id"],
                    "shelf": row["shelf"],
                    "title": row["title"] or "",
                    "author": row["author"] or "",
                    "publisher": row["publisher"] or "",
                    "language": row["language"] or "",
                    "confidence": row["confidence"],
                    "position": row["position"],
                    "image": row["image"],
                    "updated_at": row["updated_at"],
                    "title_score": 100.0,
                    "author_score": 0.0,
                    "publisher_score": 0.0,
                    "lexical_score": 100.0,
                    "semantic_score": 100.0,
                    "score": 100.0,
                    "reason": "Exact title match",
                }
            )

    if exact_results:

        return exact_results[:1]

    # ========================================================
    # NORMAL SEARCH
    # ========================================================

    model = None
    query_vector = None

    has_embeddings = any(
        row["embedding"] is not None
        for row in rows
    )

    if has_embeddings:

        model = get_semantic_model_safe()

        if model is not None:

            try:

                query_vector = encode_text(
                    model,
                    normalize_text(query),
                )

            except Exception:

                query_vector = None

    query_tokens = tokenize(
        query
    )

    short_query = (
        len(query_tokens) <= 2
    )

    results = []

    for row in rows:

        semantic_score = 0.0

        if (
            query_vector is not None
            and row["embedding"] is not None
        ):

            try:

                book_vector = (
                    blob_to_embedding(
                        row["embedding"]
                    )
                )

                cosine = cosine_similarity(
                    query_vector,
                    book_vector,
                )

                semantic_score = max(
                    0.0,
                    min(
                        100.0,
                        (
                            cosine + 1.0
                        ) * 50.0,
                    ),
                )

            except Exception:

                semantic_score = 0.0

        scores = calculate_result(
            query,
            row,
            semantic_score,
        )

        lexical_score = scores[
            "lexical_score"
        ]

        real_text_match = (
            has_real_textual_match(
                query,
                row["title"],
                row["author"],
                row["publisher"],
            )
        )

        if short_query:

            if not real_text_match:
                continue

            if lexical_score < 72:
                continue

        else:

            if not real_text_match:
                continue

            if (
                lexical_score < 55
                and semantic_score < 72
            ):
                continue

        if scores[
            "final_score"
        ] < 60:
            continue

        results.append(
            {
                "id": row["id"],
                "shelf": row["shelf"],
                "title": row["title"] or "",
                "author": row["author"] or "",
                "publisher": row["publisher"] or "",
                "language": row["language"] or "",
                "confidence": row["confidence"],
                "position": row["position"],
                "image": row["image"],
                "updated_at": row["updated_at"],

                "title_score": scores[
                    "title_score"
                ],

                "author_score": scores[
                    "author_score"
                ],

                "publisher_score": scores[
                    "publisher_score"
                ],

                "lexical_score": scores[
                    "lexical_score"
                ],

                "semantic_score": scores[
                    "semantic_score"
                ],

                "score": scores[
                    "final_score"
                ],

                "reason": scores[
                    "reason"
                ],
            }
        )

    results.sort(
        key=lambda item: (
            item["score"],
            item["title_score"],
            item["publisher_score"],
            item["author_score"],
        ),
        reverse=True,
    )

    return results[:5]


# ============================================================
# DATABASE STATISTICS
# ============================================================

def database_statistics():

    connection = get_connection()

    shelves = connection.execute(
        """
        SELECT COUNT(DISTINCT shelf)
        FROM books
        """
    ).fetchone()[0]

    books = connection.execute(
        """
        SELECT COUNT(*)
        FROM books
        """
    ).fetchone()[0]

    issues = connection.execute(
        """
        SELECT COUNT(*)
        FROM scan_issues
        """
    ).fetchone()[0]

    connection.close()

    return shelves, books, issues


# ============================================================
# API KEY
# ============================================================

environment_api_key = os.getenv(
    "GEMINI_API_KEY"
)

if environment_api_key:

    api_key = environment_api_key

    st.success(
        "Gemini API key loaded from environment."
    )

else:

    api_key = st.text_input(
        "Gemini API Key",
        type="password",
        help=(
            "Optional if GEMINI_API_KEY "
            "is already configured."
        ),
    )


# ============================================================
# DATABASE STATUS
# ============================================================

shelf_count, book_count, issue_count = (
    database_statistics()
)

st.header("LIBRARY DATABASE")

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "Indexed shelves",
        shelf_count,
    )

with col2:

    st.metric(
        "Detected books",
        book_count,
    )

with col3:

    st.metric(
        "Books needing review",
        issue_count,
    )


# ============================================================
# SEARCH UI
# ============================================================

st.header("SEARCH")

search_query = st.text_input(
    "Enter book name, author, publisher or keyword",
    placeholder=(
        "Example: DEVELOPING KHUSHU' IN THE PRAYER"
    ),
)

search_clicked = st.button(
    "Search",
    type="primary",
)

if search_clicked:

    if not search_query.strip():

        st.warning(
            "Please enter a search term."
        )

    else:

        with st.spinner(
            "Searching the library..."
        ):

            results = search_books(
                search_query
            )

        if not results:

            st.warning(
                "No sufficiently relevant books found."
            )

        else:

            st.success(
                f"{len(results)} result(s) found."
            )

            for result in results:

                st.markdown(
                    f"### 📖 {result['title']}"
                )

                if result["author"]:

                    st.write(
                        f"**Author:** "
                        f"{result['author']}"
                    )

                else:

                    st.write(
                        "**Author:** Not detected"
                    )

                if result["publisher"]:

                    st.write(
                        f"**Publisher:** "
                        f"{result['publisher']}"
                    )

                else:

                    st.write(
                        "**Publisher:** Not detected"
                    )

                st.write(
                    f"**Shelf:** "
                    f"{result['shelf']}"
                )

                if result["position"] is not None:

                    st.write(
                        f"**Approximate position:** "
                        f"{result['position']} "
                        f"from left"
                    )

                st.write(
                    f"**Relevance:** "
                    f"{result['score']}%"
                )

                with st.expander(
                    "Search scoring details"
                ):

                    st.write(
                        f"Title score: "
                        f"{result['title_score']}"
                    )

                    st.write(
                        f"Author score: "
                        f"{result['author_score']}"
                    )

                    st.write(
                        f"Publisher score: "
                        f"{result['publisher_score']}"
                    )

                    st.write(
                        f"Lexical score: "
                        f"{result['lexical_score']}"
                    )

                    st.write(
                        f"Semantic score: "
                        f"{result['semantic_score']}"
                    )

                    st.write(
                        f"Final score: "
                        f"{result['score']}"
                    )

                    st.write(
                        f"Match reason: "
                        f"{result['reason']}"
                    )

                image_filename = result[
                    "image"
                ]

                if image_filename:

                    image_path = (
                        SHELVES_DIR
                        / image_filename
                    )

                    if image_path.exists():

                        try:

                            shelf_image = Image.open(
                                image_path
                            )

                            st.image(
                                shelf_image,
                                caption=(
                                    f"Current shelf: "
                                    f"{result['shelf']}"
                                ),
                                use_container_width=True,
                            )

                        except Exception as error:

                            st.warning(
                                "Shelf image could not be opened: "
                                f"{error}"
                            )

                    else:

                        st.info(
                            "Shelf image is not stored locally. "
                            "The book text is still available."
                        )

                st.divider()


# ============================================================
# PARTIALLY DETECTED / ERROR BOOKS
# ============================================================

st.header(
    "⚠️ BOOKS NEEDING REVIEW"
)

st.write(
    "These are books Gemini could see but could not "
    "fully identify. The app keeps the words it could "
    "read, the shelf, position and shelf image."
)

issues = get_scan_issues()

if not issues:

    st.info(
        "No partially detected books."
    )

else:

    for issue in issues:

        partial_text = (
            issue["partial_text"]
            or "No readable text"
        )

        st.markdown(
            f"### ⚠️ {partial_text}"
        )

        st.write(
            f"**Shelf:** {issue['shelf']}"
        )

        if issue["position"] is not None:

            st.write(
                f"**Approximate position:** "
                f"{issue['position']} from left"
            )

        if issue["reason"]:

            st.write(
                f"**What happened:** "
                f"{issue['reason']}"
            )

        st.write(
            f"**Text Gemini could read:** "
            f"{partial_text}"
        )

        image_filename = issue[
            "image"
        ]

        if image_filename:

            image_path = (
                SHELVES_DIR
                / image_filename
            )

            if image_path.exists():

                try:

                    issue_image = Image.open(
                        image_path
                    )

                    st.image(
                        issue_image,
                        caption=(
                            f"Shelf image: "
                            f"{issue['shelf']}"
                        ),
                        use_container_width=True,
                    )

                except Exception as error:

                    st.warning(
                        f"Could not open shelf image: "
                        f"{error}"
                    )

            else:

                st.info(
                    f"Shelf image not available: "
                    f"{image_filename}"
                )

        with st.expander(
            "Gemini raw response"
        ):

            st.code(
                issue["raw_response"] or "",
                language="json",
            )

        st.divider()


# ============================================================
# SCAN ONE SHELF
# ============================================================

st.header("SCAN SHELF")

shelf_input = st.text_input(
    "Shelf number",
    placeholder="H3004",
)

uploaded_file = st.file_uploader(
    "Upload shelf image",
    type=[
        "jpg",
        "jpeg",
        "png",
    ],
)


if (
    uploaded_file is not None
    and shelf_input.strip()
):

    shelf_name = normalize_shelf_name(
        shelf_input
    )

    try:

        uploaded_image = Image.open(
            uploaded_file
        ).convert("RGB")

        display_path = (
            SHELVES_DIR
            / f"{shelf_name}.jpg"
        )

        uploaded_image.save(
            display_path,
            format="JPEG",
            quality=95,
        )

        st.image(
            uploaded_image,
            caption=(
                f"Current image: "
                f"{shelf_name}.jpg"
            ),
            use_container_width=True,
        )

    except Exception as error:

        st.error(
            f"Could not save shelf image: "
            f"{error}"
        )


if st.button(
    "Scan Shelf"
):

    if not api_key:

        st.error(
            "Gemini API key is missing."
        )

    elif uploaded_file is None:

        st.error(
            "Please upload a shelf image."
        )

    elif not shelf_input.strip():

        st.error(
            "Please enter a shelf number."
        )

    else:

        shelf_name = normalize_shelf_name(
            shelf_input
        )

        image_path = (
            SHELVES_DIR
            / f"{shelf_name}.jpg"
        )

        try:

            with st.spinner(
                "Gemini is reading the shelf..."
            ):

                raw_response = (
                    analyze_shelf_with_gemini(
                        image_path,
                        api_key,
                    )
                )

            with st.expander(
                "Raw Gemini response"
            ):

                st.code(
                    raw_response,
                    language="json",
                )

            try:

                raw_items = (
                    parse_gemini_json(
                        raw_response
                    )
                )

                items = (
                    clean_gemini_books(
                        raw_items
                    )
                )

                # ------------------------------------------------
                # SEPARATE GOOD BOOKS FROM PROBLEM BOOKS
                # ------------------------------------------------

                detected_books = []

                partial_books = []

                for item in items:

                    if item["status"] == "detected":

                        if item["title"]:

                            detected_books.append(
                                item
                            )

                    else:

                        partial_books.append(
                            item
                        )

                # ------------------------------------------------
                # SAVE DETECTED BOOKS
                # ------------------------------------------------

                inserted_ids = (
                    save_books_to_database(
                        shelf=shelf_name,
                        books=detected_books,
                        image_filename=(
                            image_path.name
                        ),
                    )
                )

                # ------------------------------------------------
                # SAVE PARTIAL / ERROR BOOKS
                # ------------------------------------------------

                for item in partial_books:

                    save_scan_issue(
                        shelf=shelf_name,
                        image=image_path.name,
                        partial_text=(
                            item["partial_text"]
                            or item["title"]
                        ),
                        reason=item["reason"],
                        position=item["position"],
                        raw_response=raw_response,
                    )

                st.success(
                    f"{shelf_name} successfully updated. "
                    f"{len(inserted_ids)} fully detected "
                    f"book(s) indexed."
                )

                if partial_books:

                    st.warning(
                        f"{len(partial_books)} book(s) "
                        f"could not be fully read. "
                        f"They were saved under "
                        f"'Books Needing Review'."
                    )

                    for item in partial_books:

                        st.write(
                            "⚠️ "
                            + (
                                item["partial_text"]
                                or "Unreadable book"
                            )
                        )

                if detected_books:

                    st.subheader(
                        "Detected Books"
                    )

                    st.dataframe(
                        detected_books,
                        use_container_width=True,
                        hide_index=True,
                    )

                else:

                    st.warning(
                        "Gemini did not fully detect "
                        "any readable books."
                    )

                if partial_books:

                    st.subheader(
                        "Partially Detected Books"
                    )

                    st.dataframe(
                        partial_books,
                        use_container_width=True,
                        hide_index=True,
                    )

            except json.JSONDecodeError as error:

                # ------------------------------------------------
                # EVEN IF GEMINI RETURNS INVALID JSON,
                # KEEP THE SHELF IMAGE AND RAW RESPONSE.
                # ------------------------------------------------

                save_scan_issue(
                    shelf=shelf_name,
                    image=image_path.name,
                    partial_text="Gemini returned unreadable data",
                    reason=(
                        "Gemini response could not be "
                        "converted into the expected JSON format."
                    ),
                    position=None,
                    raw_response=raw_response,
                )

                st.error(
                    f"Gemini returned invalid JSON: "
                    f"{error}"
                )

                st.info(
                    "The shelf image has been preserved and "
                    "this scan has been added to Books Needing Review."
                )

            except Exception as error:

                save_scan_issue(
                    shelf=shelf_name,
                    image=image_path.name,
                    partial_text="Scan result requires review",
                    reason=str(error),
                    position=None,
                    raw_response=raw_response,
                )

                st.error(
                    f"Could not save Gemini results: "
                    f"{error}"
                )

        except Exception as error:

            # ------------------------------------------------
            # GEMINI SCAN FAILURE
            # ------------------------------------------------

            save_scan_issue(
                shelf=shelf_name,
                image=image_path.name,
                partial_text="Gemini scan failed",
                reason=str(error),
                position=None,
                raw_response="",
            )

            st.error(
                f"Gemini scan failed: "
                f"{error}"
            )


# ============================================================
# BULK RE-INDEX
# ============================================================

st.header("BULK SHELF INDEXING")

st.write(
    "Place shelf photographs inside the "
    "`shelves` folder using names such as "
    "`SHELF-H1002.jpg`, `SHELF-H2003.jpg`, etc."
)

if st.button(
    "Re-index All Shelves"
):

    if not api_key:

        st.error(
            "Gemini API key is missing."
        )

    else:

        shelf_files = []

        for path in sorted(
            SHELVES_DIR.iterdir()
        ):

            if not path.is_file():
                continue

            # ------------------------------------------------
            # Supports:
            #
            # SHELF-H1002.jpg
            # SHELF-H2003.jpg
            # SHELF-01.jpg
            # ------------------------------------------------

            if not path.stem.upper().startswith(
                "SHELF-"
            ):
                continue

            extension = (
                path.suffix.lower()
            )

            if extension not in {
                ".jpg",
                ".jpeg",
                ".png",
            }:
                continue

            shelf = path.stem.upper()

            shelf_files.append(
                (
                    shelf,
                    path,
                )
            )

        if not shelf_files:

            st.warning(
                "No shelf images found in the shelves folder."
            )

        else:

            progress = st.progress(
                0
            )

            status = st.empty()

            processed = 0
            total_books = 0
            total_partial = 0
            errors = []

            total = len(
                shelf_files
            )

            for index, (
                shelf,
                image_path,
            ) in enumerate(
                shelf_files,
                start=1,
            ):

                status.write(
                    f"Processing {index} of "
                    f"{total}: {shelf}"
                )

                try:

                    raw_response = (
                        analyze_shelf_with_gemini(
                            image_path,
                            api_key,
                        )
                    )

                    raw_items = (
                        parse_gemini_json(
                            raw_response
                        )
                    )

                    items = (
                        clean_gemini_books(
                            raw_items
                        )
                    )

                    detected_books = []
                    partial_books = []

                    for item in items:

                        if (
                            item["status"]
                            == "detected"
                            and item["title"]
                        ):

                            detected_books.append(
                                item
                            )

                        else:

                            partial_books.append(
                                item
                            )

                    inserted_ids = (
                        save_books_to_database(
                            shelf=shelf,
                            books=detected_books,
                            image_filename=(
                                image_path.name
                            ),
                        )
                    )

                    total_books += len(
                        inserted_ids
                    )

                    # Save partial books.
                    for item in partial_books:

                        save_scan_issue(
                            shelf=shelf,
                            image=image_path.name,
                            partial_text=(
                                item["partial_text"]
                                or item["title"]
                            ),
                            reason=item["reason"],
                            position=item["position"],
                            raw_response=raw_response,
                        )

                        total_partial += 1

                    processed += 1

                except Exception as error:

                    errors.append(
                        {
                            "shelf": shelf,
                            "image": image_path.name,
                            "error": str(error),
                        }
                    )

                    save_scan_issue(
                        shelf=shelf,
                        image=image_path.name,
                        partial_text=(
                            "Shelf scan failed"
                        ),
                        reason=str(error),
                        position=None,
                        raw_response="",
                    )

                progress.progress(
                    index / total
                )

            status.success(
                "Re-indexing complete."
            )

            st.write(
                f"**Shelves processed:** "
                f"{processed}"
            )

            st.write(
                f"**Books detected:** "
                f"{total_books}"
            )

            st.write(
                f"**Books needing review:** "
                f"{total_partial}"
            )

            st.write(
                f"**Errors:** "
                f"{len(errors)}"
            )

            if errors:

                st.error(
                    "Some shelves could not be indexed."
                )

                st.dataframe(
                    errors,
                    use_container_width=True,
                    hide_index=True,
                )

            else:

                st.success(
                    "All shelf images were indexed successfully."
                )


# ============================================================
# MODEL / SEARCH STATUS
# ============================================================

with st.expander(
    "System status"
):

    st.write(
        f"Gemini model: `{GEMINI_MODEL}`"
    )

    st.write(
        "Semantic model: "
        f"`{SEMANTIC_MODEL_NAME}`"
    )

    st.write(
        f"Database: `{DATABASE_FILE}`"
    )

    st.write(
        f"Shelves folder: `{SHELVES_DIR}`"
    )

    st.write(
        "Search order: "
        "exact title → exact/substring → fuzzy → semantic"
    )

    st.write(
        "Exact title matches return only the exact book."
    )

    st.write(
        "Semantic-only weak matches are rejected."
    )

    st.write(
        "Partially readable books are stored separately "
        "for manual review."
    )