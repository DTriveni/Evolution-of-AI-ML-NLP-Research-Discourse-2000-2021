"""Build the cleaned arXiv corpus used by every notebook in this project.

Script version of ``src/01_data_cleaning_pipeline.ipynb``. It downloads the raw
abstracts from HuggingFace, cleans them, keeps AI, ML and NLP papers, and writes
``data/processed/cleaned_dataset.parquet``.

Run it from anywhere::

    python notebooks/DataLoading.py

Output columns: ``id``, ``year``, ``title``, ``abstract`` (list of lemmatised
tokens), ``category`` and ``period``.
"""

import re
from pathlib import Path

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

DATASET_NAME = "gfissore/arxiv-abstracts-2021"
OUTPUT_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "cleaned_dataset.parquet"

# cs.LG is machine learning, cs.CL is NLP, cs.AI is artificial intelligence.
TARGET_CATEGORIES = {"cs.lg", "cs.cl", "cs.ai"}

# Minimum number of tokens left in an abstract after cleaning.
MIN_ABSTRACT_WORDS = 50

# Common academic words that say little about a paper's topic.
CUSTOM_STOPWORDS = {
    "paper", "show", "shown", "shows",
    "study", "work", "also", "used", "use", "using", "based", "data", "new", "two", "one", "may",
    "well", "different", "present", "problem", "consider",
    "however", "thus", "therefore", "find", "found", "give",
    "given", "provide", "large", "high", "many", "first",
    "set", "number", "form", "type", "way", "case", "order", "ha",
}

_NEW_ID = re.compile(r"^\d{4}\.\d{4,5}$")       # 1706.03762
_OLD_ID = re.compile(r"^[a-z\-]+/\d{7}$")       # cs/9308102
_VERSION = re.compile(r"v\d+$")                 # trailing v2
_WHITESPACE = re.compile(r"\s+")
_NON_ASCII = re.compile(r"[^\x00-\x7F]+")
_CONTROL = re.compile(r"[\n\r\t\x7f]")
_ALL_PUNCT = re.compile(r"[^\w\s]")

nltk.download("wordnet", quiet=True)
nltk.download("stopwords", quiet=True)

ALL_STOPWORDS = set(stopwords.words("english")) | CUSTOM_STOPWORDS
lemmatizer = WordNetLemmatizer()


def standardize_id(arxiv_id):
    """Convert an arXiv ID to the ``YYMM.NNNNN`` format.

    Handles old IDs with a subject prefix and new numeric IDs, and removes
    version suffixes such as ``v2``. Returns ``None`` for unrecognised IDs.
    """
    if not arxiv_id:
        return None
    arxiv_id = _VERSION.sub("", arxiv_id.strip())
    if _NEW_ID.match(arxiv_id):
        return arxiv_id
    if _OLD_ID.match(arxiv_id):
        _, num = arxiv_id.split("/")
        return f"{num[:4]}.{num[4:]}"
    return None


def extract_year(arxiv_id):
    """Return the four-digit year encoded in an arXiv ID, or ``None``.

    Two-digit years from 91 upwards belong to the 1900s, because arXiv started
    in 1991. All others belong to the 2000s. The result is a plain ``int`` to
    avoid type conflicts when the dataset is written.
    """
    if not arxiv_id:
        return None
    try:
        arxiv_id = _VERSION.sub("", arxiv_id.strip())
        if "/" in arxiv_id:
            yy = int(arxiv_id.split("/")[1][:2])
        elif _NEW_ID.match(arxiv_id):
            yy = int(arxiv_id[:2])
        else:
            return None
    except (IndexError, ValueError):
        return None
    return 1900 + yy if yy >= 91 else 2000 + yy


def clean_title(title):
    """Lowercase a title and collapse its whitespace."""
    if not title:
        return None
    return _WHITESPACE.sub(" ", title.strip()).lower()


def clean_abstract(text):
    """Reduce an abstract to lowercase ASCII words separated by single spaces.

    Non-ASCII characters, control characters and punctuation become spaces.
    Stopwords are removed later, in :func:`tokenize_lemmatize`.
    """
    if not text:
        return None
    text = text.strip()
    text = _NON_ASCII.sub(" ", text)
    text = _CONTROL.sub(" ", text)
    text = _ALL_PUNCT.sub(" ", text)
    return _WHITESPACE.sub(" ", text).lower()


def extract_primary_category(categories):
    """Return the paper's category if it is in ``TARGET_CATEGORIES``.

    Notes
    -----
    The dataset stores all categories of a paper in one string inside a list,
    such as ``["cs.CL cs.LG"]``. This function compares that whole string with
    the targets, so it keeps papers listed under one category only and drops
    cross-listed papers. The published results use this corpus, so the
    behaviour is kept. See "Limitations" in the README.
    """
    if not categories:
        return None
    if isinstance(categories, str):
        categories = categories.split()
    primary = categories[0].lower()
    return primary if primary in TARGET_CATEGORIES else None


def assign_period(year):
    """Return the five-year period of a year, such as ``"2015-2019"``."""
    if year is None:
        return None
    start = (year // 5) * 5
    return f"{start}-{start + 4}"


def _base_tokens(text):
    """Split cleaned text and drop stopwords, short words and non-words.

    Returns ``None`` when nothing is left.
    """
    if not text:
        return None
    tokens = [
        t for t in text.split()
        if t.isalpha() and len(t) > 2 and t not in ALL_STOPWORDS
    ]
    return tokens if tokens else None


def tokenize_lemmatize(text):
    """Return the lemmatised tokens of a cleaned abstract, or an empty list."""
    tokens = _base_tokens(text)
    if tokens is None:
        return []
    return [lemmatizer.lemmatize(t) for t in tokens]


def clean_batch(batch):
    """Clean a batch of raw records for ``Dataset.map(..., batched=True)``.

    Parameters
    ----------
    batch : dict[str, list]
        Raw columns. Needs ``id``, ``title``, ``abstract`` and ``categories``.

    Returns
    -------
    dict[str, list]
        The six output columns. A value is ``None`` where a record could not be
        read or is outside the target categories.
    """
    ids = batch["id"]
    years = [extract_year(x) for x in ids]
    cleaned_texts = [clean_abstract(x) for x in batch["abstract"]]

    return {
        "id": [standardize_id(x) for x in ids],
        "year": years,
        "title": [clean_title(x) for x in batch["title"]],
        "abstract": [tokenize_lemmatize(t) for t in cleaned_texts],
        "category": [extract_primary_category(x) for x in batch["categories"]],
        "period": [assign_period(y) for y in years],
    }


def keep_record(record):
    """Return ``True`` if a cleaned record is complete and long enough."""
    return (
        record["abstract"] is not None
        and len(record["abstract"]) >= MIN_ABSTRACT_WORDS
        and record["year"] is not None
        and record["category"] is not None
    )


def main():
    """Download, clean, filter and save the corpus."""
    from datasets import Features, Sequence, Value, load_dataset

    dataset = load_dataset(DATASET_NAME, split="train")
    print("Initial dataset size:", len(dataset))

    dataset = dataset.map(
        clean_batch,
        batched=True,
        batch_size=1000,
        desc="Cleaning dataset",
        remove_columns=dataset.column_names,
        features=Features({
            "id": Value("string"),
            "year": Value("int32"),
            "title": Value("string"),
            "abstract": Sequence(Value("string")),
            "category": Value("string"),
            "period": Value("string"),
        }),
        load_from_cache_file=False,
    )
    dataset = dataset.filter(keep_record, desc="Filtering abstracts")

    print("Final dataset size:", len(dataset))
    print("Sample row:", dataset[0])

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(str(OUTPUT_PATH))
    print("Saved to", OUTPUT_PATH)


if __name__ == "__main__":
    main()
