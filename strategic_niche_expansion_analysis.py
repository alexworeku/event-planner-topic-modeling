#!/usr/bin/env python3
"""
Strategic Niche Expansion Analysis for Yelp Event Planning businesses.

Pipeline outputs:
1) Niche metrics (market volume, sentiment, competitor saturation)
2) BERTopic topic discovery summary
3) Negative grievance n-grams by niche
4) Strategic opportunity matrix plot
5) Decision brief markdown with recommendation and implementation plan
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

# Stabilize scientific stack in constrained runtimes.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS, TfidfVectorizer
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

try:
    import spacy
except ImportError:  # pragma: no cover
    spacy = None


DESTINATION_KEYWORDS = [
    "beach",
    "travel",
    "resort",
    "flight",
    "ceremony",
    "island",
    "guest-list",
    "hotel",
]
CORPORATE_KEYWORDS = [
    "retreat",
    "keynote",
    "workshop",
    "team-building",
    "conference",
    "AV",
    "buffet",
    "professional",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Strategic niche expansion analysis for Yelp Event Planning ecosystem."
    )
    parser.add_argument(
        "--city",
        default="ALL",
        help="Target city for analysis, or 'ALL' for entire Event Planning industry (default: ALL).",
    )
    parser.add_argument(
        "--business-path",
        default="yelp_dataset/yelp_academic_dataset_business.json",
        help="Path to Yelp business JSON lines file.",
    )
    parser.add_argument(
        "--review-path",
        default="yelp_dataset/yelp_academic_dataset_review.json",
        help="Path to Yelp review JSON lines file (used as fallback).",
    )
    parser.add_argument(
        "--event-review-csv",
        default="yelp_dataset/event_planner_reviews.csv",
        help="Path to pre-filtered Event Planning reviews CSV (if available).",
    )
    parser.add_argument(
        "--cutoff-date",
        default="2020-01-31",
        help="Exclusive cutoff date for pre-pandemic reviews (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=200_000,
        help="Chunk size for review file processing.",
    )
    parser.add_argument(
        "--topic-limit",
        type=int,
        default=6,
        help="Approximate upper bound for BERTopic topic count in summary output.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/strategic_niche",
        help="Directory where outputs are written.",
    )
    parser.add_argument(
        "--max-topic-docs",
        type=int,
        default=20_000,
        help="Maximum number of documents used for BERTopic preprocessing/modeling.",
    )
    parser.add_argument(
        "--max-grievance-reviews",
        type=int,
        default=50_000,
        help="Maximum negative reviews per niche used for grievance n-grams.",
    )
    parser.add_argument(
        "--lemmatizer",
        choices=["heuristic", "spacy"],
        default="heuristic",
        help="Lemmatization backend. 'heuristic' is faster and offline-safe.",
    )
    parser.add_argument(
        "--sentiment-method",
        choices=["auto", "bert", "stars_proxy"],
        default="bert",
        help="Sentiment method. 'auto' tries BERT then falls back to stars_proxy.",
    )
    parser.add_argument(
        "--bert-model",
        default="distilbert-base-uncased-finetuned-sst-2-english",
        help="Hugging Face model id/path for BERT sentiment.",
    )
    parser.add_argument(
        "--bert-batch-size",
        type=int,
        default=64,
        help="Batch size for BERT sentiment inference.",
    )
    parser.add_argument(
        "--bert-max-length",
        type=int,
        default=128,
        help="Max token length for BERT sentiment inference.",
    )
    return parser.parse_args()


def normalize_keyword_for_feature(keyword: str) -> str:
    return keyword.lower().replace("-", " ")


def keyword_to_regex_piece(keyword: str) -> str:
    escaped = re.escape(keyword.lower())
    escaped = escaped.replace(r"\-", r"[-\s]?")
    return escaped


def bucket_regex(keywords: Sequence[str]) -> str:
    pieces = [keyword_to_regex_piece(word) for word in keywords]
    return rf"(?<!\w)(?:{'|'.join(pieces)})(?!\w)"


def load_target_businesses(
    business_path: Path,
    city: str,
) -> pd.DataFrame:
    businesses = pd.read_json(business_path, lines=True)
    category_mask = businesses["categories"].str.contains("Event Planning", na=False)
    if city.casefold() == "all":
        filtered = businesses.loc[category_mask, ["business_id", "name", "city"]]
    else:
        city_mask = businesses["city"].fillna("").str.casefold() == city.casefold()
        filtered = businesses.loc[category_mask & city_mask, ["business_id", "name", "city"]]
    return filtered.reset_index(drop=True)


def load_reviews_from_event_csv(
    csv_path: Path,
    business_ids: set[str],
    cutoff_date: str,
    chunk_size: int,
) -> pd.DataFrame:
    keep_cols = ["review_id", "business_id", "stars", "text", "date"]
    chunks: List[pd.DataFrame] = []
    for chunk in pd.read_csv(csv_path, usecols=keep_cols, chunksize=chunk_size):
        chunk = chunk.loc[chunk["business_id"].isin(business_ids)]
        chunk = chunk.loc[chunk["date"].astype(str).str[:10] < cutoff_date]
        if not chunk.empty:
            chunks.append(chunk)
    if not chunks:
        return pd.DataFrame(columns=keep_cols)
    return pd.concat(chunks, ignore_index=True)


def load_reviews_from_raw_json(
    review_path: Path,
    business_ids: set[str],
    cutoff_date: str,
    chunk_size: int,
) -> pd.DataFrame:
    keep_cols = ["review_id", "business_id", "stars", "text", "date"]
    chunks: List[pd.DataFrame] = []
    for chunk in pd.read_json(review_path, lines=True, chunksize=chunk_size):
        subset = chunk.loc[chunk["business_id"].isin(business_ids), keep_cols]
        subset = subset.loc[subset["date"].astype(str).str[:10] < cutoff_date]
        if not subset.empty:
            chunks.append(subset)
    if not chunks:
        return pd.DataFrame(columns=keep_cols)
    return pd.concat(chunks, ignore_index=True)


def _resolve_pos_neg_indices(id2label: dict) -> Tuple[int, int]:
    lowered = {int(k): str(v).lower() for k, v in id2label.items()}
    pos_candidates = [idx for idx, label in lowered.items() if "pos" in label or "5" in label or "4" in label]
    neg_candidates = [idx for idx, label in lowered.items() if "neg" in label or "1" in label or "2" in label]
    if pos_candidates and neg_candidates:
        return pos_candidates[0], neg_candidates[0]
    # SST-2 style default
    if len(lowered) == 2:
        return 1, 0
    # Fallback for multi-class: highest index positive-ish, lowest negative-ish
    keys = sorted(lowered.keys())
    return keys[-1], keys[0]


def _score_with_stars_proxy(stars: pd.Series) -> pd.Series:
    return (((stars.astype(float) - 1.0) / 4.0) * 2.0 - 1.0).fillna(0.0)


def score_with_bert(
    texts: Sequence[str],
    model_name_or_path: str,
    batch_size: int = 64,
    max_length: int = 128,
) -> np.ndarray:
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_name_or_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    pos_idx, neg_idx = _resolve_pos_neg_indices(model.config.id2label)
    scores: List[np.ndarray] = []

    text_list = [str(t) for t in texts]
    for start in range(0, len(text_list), batch_size):
        if start and start % max(5000, batch_size * 50) == 0:
            print(f"[stage] BERT sentiment progress: {start}/{len(text_list)}", flush=True)
        batch = text_list[start : start + batch_size]
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}
        with torch.no_grad():
            logits = model(**encoded).logits
            probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
        batch_scores = probs[:, pos_idx] - probs[:, neg_idx]
        scores.append(batch_scores.astype(np.float32))

    if not scores:
        return np.array([], dtype=np.float32)
    return np.concatenate(scores)


def _heuristic_lemma(token: str) -> str:
    irregular = {
        "children": "child",
        "men": "man",
        "women": "woman",
        "people": "person",
        "teeth": "tooth",
        "feet": "foot",
    }
    if token in irregular:
        return irregular[token]
    if len(token) <= 3:
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("ing") and len(token) > 5:
        base = token[:-3]
        if len(base) > 2 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if token.endswith("ed") and len(token) > 4:
        base = token[:-2]
        if len(base) > 2 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if token.endswith("s") and not token.endswith("ss") and len(token) > 3:
        return token[:-1]
    return token


def _clean_and_lemmatize_text_heuristic(texts: Iterable[str]) -> List[str]:
    cleaned: List[str] = []
    stopwords = set(ENGLISH_STOP_WORDS)
    for text in texts:
        raw = text if isinstance(text, str) else ""
        tokens = re.findall(r"[a-z]+", raw.lower())
        lemmas = [_heuristic_lemma(tok) for tok in tokens if tok not in stopwords]
        cleaned.append(" ".join(lemmas))
    return cleaned


def _clean_and_lemmatize_text_spacy(texts: Iterable[str]) -> List[str]:
    if spacy is None:
        raise RuntimeError("spaCy is not installed. Use --lemmatizer heuristic.")
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    cleaned: List[str] = []
    text_list = [text if isinstance(text, str) else "" for text in texts]
    for doc in nlp.pipe(text_list, batch_size=350, n_process=1):
        lemmas = [
            token.lemma_.lower()
            for token in doc
            if token.is_alpha and not token.is_stop and token.lemma_ != "-PRON-"
        ]
        cleaned.append(" ".join(lemmas))
    return cleaned


def clean_and_lemmatize_text(texts: Iterable[str], method: str = "heuristic") -> List[str]:
    if method == "spacy":
        return _clean_and_lemmatize_text_spacy(texts)
    return _clean_and_lemmatize_text_heuristic(texts)


def extract_top_negative_ngrams(
    clean_texts: Sequence[str],
    top_n: int = 10,
) -> List[Tuple[str, int]]:
    filtered = [text for text in clean_texts if text and text.strip()]
    if len(filtered) < 5:
        return []
    vectorizer = CountVectorizer(ngram_range=(2, 3), min_df=2, max_features=5000)
    matrix = vectorizer.fit_transform(filtered)
    freqs = np.asarray(matrix.sum(axis=0)).ravel()
    if freqs.size == 0:
        return []
    terms = vectorizer.get_feature_names_out()
    idx = np.argsort(freqs)[::-1][:top_n]
    return [(terms[i], int(freqs[i])) for i in idx]


def _prepare_numba_cache_patch() -> None:
    # Work around numba cache-locator issues in this runtime.
    try:
        import numba.core.dispatcher  # type: ignore

        numba.core.dispatcher.Dispatcher.enable_caching = lambda self: None
        try:
            import numba.np.ufunc.ufuncbuilder as ub  # type: ignore

            if hasattr(ub, "UFuncDispatcher"):
                ub.UFuncDispatcher.enable_caching = lambda self: None
        except Exception:
            pass
    except Exception:
        pass


def run_bertopic_topic_model(
    documents: Sequence[str],
    destination_keywords: Sequence[str],
    corporate_keywords: Sequence[str],
    topic_limit: int,
) -> pd.DataFrame:
    docs = [doc for doc in documents if doc and doc.strip()]
    if len(docs) < 100:
        return pd.DataFrame(
            columns=[
                "topic_id",
                "topic_size",
                "top_terms",
                "destination_weight",
                "corporate_weight",
                "topic_hint",
            ]
        )

    _prepare_numba_cache_patch()
    from bertopic import BERTopic  # Imported lazily to keep startup resilient.

    vectorizer = CountVectorizer(
        stop_words="english",
        max_df=0.95,
        min_df=5,
        max_features=7000,
        ngram_range=(1, 2),
    )
    tfidf = TfidfVectorizer(
        stop_words="english",
        max_df=0.95,
        min_df=5,
        max_features=12000,
        ngram_range=(1, 2),
    )
    tfidf_matrix = tfidf.fit_transform(docs)
    if tfidf_matrix.shape[1] == 0:
        return pd.DataFrame(
            columns=[
                "topic_id",
                "topic_size",
                "top_terms",
                "destination_weight",
                "corporate_weight",
                "topic_hint",
            ]
        )

    n_components = min(100, tfidf_matrix.shape[1] - 1, tfidf_matrix.shape[0] - 1)
    if n_components < 5:
        return pd.DataFrame(
            columns=[
                "topic_id",
                "topic_size",
                "top_terms",
                "destination_weight",
                "corporate_weight",
                "topic_hint",
            ]
        )
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    embeddings = svd.fit_transform(tfidf_matrix)

    topic_model = BERTopic(
        embedding_model=None,
        vectorizer_model=vectorizer,
        min_topic_size=30,
        nr_topics=max(2, topic_limit),
        calculate_probabilities=False,
        verbose=False,
    )
    topic_model.fit_transform(docs, embeddings=embeddings)

    topic_info = topic_model.get_topic_info()
    topic_info = topic_info.loc[topic_info["Topic"] != -1].copy()
    if topic_info.empty:
        return pd.DataFrame(
            columns=[
                "topic_id",
                "topic_size",
                "top_terms",
                "destination_weight",
                "corporate_weight",
                "topic_hint",
            ]
        )

    topic_info = topic_info.sort_values("Count", ascending=False).head(topic_limit)
    destination_features = [normalize_keyword_for_feature(w) for w in destination_keywords]
    corporate_features = [normalize_keyword_for_feature(w) for w in corporate_keywords]

    rows = []
    for _, row in topic_info.iterrows():
        topic_id = int(row["Topic"])
        topic_terms = topic_model.get_topic(topic_id) or []
        top_terms = ", ".join(term for term, _score in topic_terms[:12])
        term_score = {term: float(score) for term, score in topic_terms}
        destination_weight = float(sum(term_score.get(w, 0.0) for w in destination_features))
        corporate_weight = float(sum(term_score.get(w, 0.0) for w in corporate_features))
        if destination_weight > corporate_weight * 1.2:
            hint = "destination-leaning"
        elif corporate_weight > destination_weight * 1.2:
            hint = "corporate-leaning"
        else:
            hint = "mixed"
        rows.append(
            {
                "topic_id": topic_id,
                "topic_size": int(row["Count"]),
                "top_terms": top_terms,
                "destination_weight": round(destination_weight, 3),
                "corporate_weight": round(corporate_weight, 3),
                "topic_hint": hint,
            }
        )
    return pd.DataFrame(rows)


def build_implementation_actions(grievance_ngrams: Sequence[Tuple[str, int]]) -> List[str]:
    actions: List[str] = []
    for gram, _count in grievance_ngrams:
        if "communicat" in gram:
            actions.append("Implement a same-day response SLA with proactive milestone updates.")
        elif "hidden" in gram or "fee" in gram or "cost" in gram:
            actions.append(
                "Publish transparent package pricing with line-item travel and service fees."
            )
        elif "late" in gram or "delay" in gram or "time" in gram:
            actions.append("Add a timeline owner role and a pre-event run-of-show checklist.")
        elif "av" in gram or "audio" in gram or "mic" in gram or "projector" in gram:
            actions.append("Include on-site tech support and a mandatory AV rehearsal.")
        elif "staff" in gram or "rude" in gram or "service" in gram:
            actions.append("Run hospitality escalation training for coordinators and event staff.")
        elif "contract" in gram:
            actions.append("Simplify contract language and add explicit change-order workflows.")
        elif "food" in gram or "buffet" in gram:
            actions.append("Introduce tasting checkpoints and day-of catering quality controls.")

    deduped: List[str] = []
    seen = set()
    for action in actions:
        if action not in seen:
            deduped.append(action)
            seen.add(action)
    if not deduped:
        deduped.append("Position service guarantees around reliability, clarity, and execution.")
    return deduped[:5]


def compute_opportunity_scores(metrics_df: pd.DataFrame) -> pd.DataFrame:
    result = metrics_df.copy()
    volume_scale = result["market_volume"].max() or 1
    saturation_scale = result["competitor_saturation"].max() or 1

    result["demand_norm"] = result["market_volume"] / volume_scale
    # Map sentiment from [-1, 1] to dissatisfaction [0, 1].
    result["dissatisfaction_norm"] = 1 - ((result["avg_sentiment"] + 1) / 2)
    result["saturation_norm"] = result["competitor_saturation"] / saturation_scale

    result["opportunity_score"] = (
        0.50 * result["demand_norm"]
        + 0.35 * result["dissatisfaction_norm"]
        + 0.15 * (1 - result["saturation_norm"])
    )
    return result


def create_matrix_plot(metrics_df: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(9, 6))
    ax = sns.scatterplot(
        data=metrics_df,
        x="market_volume",
        y="avg_sentiment",
        hue="niche",
        size="competitor_saturation",
        sizes=(300, 1000),
        palette=["#1f77b4", "#d62728"],
        legend="full",
    )
    for _, row in metrics_df.iterrows():
        ax.text(
            row["market_volume"] * 1.01,
            row["avg_sentiment"] + 0.01,
            row["niche"],
            fontsize=10,
        )
    ax.set_title("Strategic Opportunity Matrix: Demand vs Sentiment")
    ax.set_xlabel("Market Demand (Review Volume)")
    ax.set_ylabel("Average Sentiment")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def dataframe_to_markdown_table(df: pd.DataFrame) -> str:
    columns = list(df.columns)
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    body_rows = []
    for _, row in df.iterrows():
        values = []
        for col in columns:
            value = row[col]
            if isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value))
        body_rows.append("| " + " | ".join(values) + " |")
    return "\n".join([header, separator] + body_rows)


def main() -> None:
    args = parse_args()
    Path(os.environ.get("MPLCONFIGDIR", "/tmp")).mkdir(parents=True, exist_ok=True)

    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)

    business_path = Path(args.business_path)
    review_path = Path(args.review_path)
    event_review_csv = Path(args.event_review_csv)
    city = args.city

    businesses = load_target_businesses(business_path, city)
    business_ids = set(businesses["business_id"])
    scope_label = "ALL cities" if city.casefold() == "all" else city
    print(f"[stage] Event Planning businesses in {scope_label}: {len(business_ids)}", flush=True)

    if not business_ids:
        if city.casefold() == "all":
            raise RuntimeError("No Event Planning businesses found in dataset.")
        raise RuntimeError(
            f"No Event Planning businesses found for city '{city}'. "
            "Check city spelling or dataset coverage."
        )

    if event_review_csv.exists():
        print("[stage] Loading reviews from event_planner_reviews.csv", flush=True)
        reviews = load_reviews_from_event_csv(
            csv_path=event_review_csv,
            business_ids=business_ids,
            cutoff_date=args.cutoff_date,
            chunk_size=args.chunk_size,
        )
        review_source = str(event_review_csv)
    else:
        print("[stage] Loading reviews from yelp_academic_dataset_review.json", flush=True)
        reviews = load_reviews_from_raw_json(
            review_path=review_path,
            business_ids=business_ids,
            cutoff_date=args.cutoff_date,
            chunk_size=args.chunk_size,
        )
        review_source = str(review_path)

    if reviews.empty:
        if city.casefold() == "all":
            raise RuntimeError("No pre-pandemic reviews found for Event Planning businesses.")
        raise RuntimeError(
            f"No pre-pandemic reviews found for Event Planning businesses in '{city}'."
        )

    print(f"[stage] Reviews in scope: {len(reviews)}", flush=True)
    reviews["text"] = reviews["text"].fillna("").astype(str)
    reviews["text_lower"] = reviews["text"].str.lower()

    destination_regex = bucket_regex(DESTINATION_KEYWORDS)
    corporate_regex = bucket_regex(CORPORATE_KEYWORDS)
    reviews["is_destination"] = reviews["text_lower"].str.contains(
        destination_regex, regex=True, na=False
    )
    reviews["is_corporate"] = reviews["text_lower"].str.contains(
        corporate_regex, regex=True, na=False
    )
    sentiment_scope_mask = reviews["is_destination"] | reviews["is_corporate"]
    reviews["sentiment"] = np.nan

    selected_method = args.sentiment_method
    sentiment_method = selected_method
    if selected_method in {"bert", "auto"}:
        try:
            sentiment_texts = reviews.loc[sentiment_scope_mask, "text"].tolist()
            print(
                f"[stage] Sentiment method: bert ({args.bert_model}) on {len(sentiment_texts)} reviews",
                flush=True,
            )
            bert_scores = score_with_bert(
                texts=sentiment_texts,
                model_name_or_path=args.bert_model,
                batch_size=args.bert_batch_size,
                max_length=args.bert_max_length,
            )
            reviews.loc[sentiment_scope_mask, "sentiment"] = bert_scores
            sentiment_method = "bert"
        except Exception as exc:
            if selected_method == "bert":
                raise RuntimeError(
                    f"BERT sentiment failed for model '{args.bert_model}'."
                ) from exc
            print(
                f"[stage] BERT sentiment unavailable ({type(exc).__name__}). Falling back to stars_proxy.",
                flush=True,
            )
            sentiment_method = "stars_proxy"

    if sentiment_method == "stars_proxy":
        print("[stage] Sentiment method: stars_proxy", flush=True)
        reviews.loc[sentiment_scope_mask, "sentiment"] = _score_with_stars_proxy(
            reviews.loc[sentiment_scope_mask, "stars"]
        )

    # Non-matching reviews are not used in niche analytics; keep stable default.
    reviews["sentiment"] = reviews["sentiment"].fillna(0.0)

    destination_reviews = reviews.loc[reviews["is_destination"]].copy()
    corporate_reviews = reviews.loc[reviews["is_corporate"]].copy()

    niche_frames = {
        "Destination Weddings": destination_reviews,
        "Corporate Retreats": corporate_reviews,
    }

    metric_rows = []
    grievance_payload: Dict[str, List[Tuple[str, int]]] = {}

    for niche_name, niche_df in niche_frames.items():
        print(f"[stage] Niche '{niche_name}': {len(niche_df)} matched reviews", flush=True)
        market_volume = int(len(niche_df))
        avg_sentiment = float(niche_df["sentiment"].mean()) if market_volume else 0.0
        saturation = int(niche_df["business_id"].nunique()) if market_volume else 0

        negative_reviews = niche_df.loc[niche_df["sentiment"] < 0]
        if len(negative_reviews) > args.max_grievance_reviews:
            negative_reviews = negative_reviews.sample(
                args.max_grievance_reviews,
                random_state=42,
            )
        print(
            f"[stage] Cleaning negative grievance reviews for {niche_name}: {len(negative_reviews)}",
            flush=True,
        )
        cleaned_negative = clean_and_lemmatize_text(
            negative_reviews["text"].tolist(),
            method=args.lemmatizer,
        )
        grievance_ngrams = extract_top_negative_ngrams(cleaned_negative)
        grievance_payload[niche_name] = grievance_ngrams

        metric_rows.append(
            {
                "niche": niche_name,
                "market_volume": market_volume,
                "avg_sentiment": round(avg_sentiment, 4),
                "competitor_saturation": saturation,
            }
        )

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df = compute_opportunity_scores(metrics_df)
    metrics_df = metrics_df.sort_values("opportunity_score", ascending=False).reset_index(drop=True)
    metrics_display_df = metrics_df[
        ["niche", "market_volume", "avg_sentiment", "competitor_saturation"]
    ].copy()

    topic_input = reviews["text"].fillna("").astype(str)
    if len(topic_input) > args.max_topic_docs:
        topic_input = topic_input.sample(args.max_topic_docs, random_state=42)
    print(f"[stage] Cleaning BERTopic documents: {len(topic_input)}", flush=True)
    topic_clean_docs = clean_and_lemmatize_text(topic_input.tolist(), method=args.lemmatizer)
    print("[stage] Running BERTopic model...", flush=True)
    topic_summary = run_bertopic_topic_model(
        documents=topic_clean_docs,
        destination_keywords=DESTINATION_KEYWORDS,
        corporate_keywords=CORPORATE_KEYWORDS,
        topic_limit=args.topic_limit,
    )
    print("[stage] BERTopic completed", flush=True)

    top_niche = metrics_df.iloc[0]["niche"]
    alt_niche = metrics_df.iloc[1]["niche"] if len(metrics_df) > 1 else None
    top_row = metrics_df.iloc[0]
    alt_row = metrics_df.iloc[1] if len(metrics_df) > 1 else None

    recommendation = f"Invest in {top_niche}."
    if alt_row is not None:
        sentiment_delta = float(top_row["avg_sentiment"] - alt_row["avg_sentiment"])
        volume_delta = int(top_row["market_volume"] - alt_row["market_volume"])
        saturation_delta = int(top_row["competitor_saturation"] - alt_row["competitor_saturation"])
    else:
        sentiment_delta = 0.0
        volume_delta = 0
        saturation_delta = 0

    recommended_actions = build_implementation_actions(grievance_payload.get(top_niche, []))

    matrix_plot_path = output_dir / "strategic_opportunity_matrix.png"
    create_matrix_plot(metrics_df, matrix_plot_path)

    metrics_path = output_dir / "niche_metrics.csv"
    topics_path = output_dir / "bertopic_topic_summary.csv"
    grievances_path = output_dir / "grievances_by_niche.json"
    brief_path = output_dir / "decision_brief.md"

    metrics_display_df.to_csv(metrics_path, index=False)
    topic_summary.to_csv(topics_path, index=False)
    grievances_path.write_text(json.dumps(grievance_payload, indent=2), encoding="utf-8")

    brief_lines = [
        "# Decision Brief: Strategic Niche Expansion",
        "",
        f"**Target Scope:** {scope_label}",
        f"**Pre-Pandemic Cutoff:** Reviews before {args.cutoff_date}",
        f"**Review Source:** `{review_source}`",
        f"**Sentiment Method:** `{sentiment_method}`",
        "",
        "## Recommendation",
        recommendation,
        "",
        "## Why",
        "- Recommendation is selected by the internal decision engine using market volume, sentiment, and competitor saturation.",
    ]
    if alt_niche is not None:
        brief_lines.extend(
            [
                f"- Versus {alt_niche}: sentiment delta = {sentiment_delta:+.3f}, "
                f"market volume delta = {volume_delta:+d}, "
                f"competitor saturation delta = {saturation_delta:+d}.",
            ]
        )

    brief_lines.extend(
        [
            "",
            "## Strategic Opportunity Matrix Metrics",
            dataframe_to_markdown_table(metrics_display_df),
            "",
            "## Grievance Signals",
        ]
    )

    for niche_name, ngrams in grievance_payload.items():
        brief_lines.append(f"### {niche_name}")
        if not ngrams:
            brief_lines.append("- No dominant negative n-grams detected.")
        else:
            for gram, freq in ngrams[:8]:
                brief_lines.append(f"- `{gram}` ({freq})")
        brief_lines.append("")

    brief_lines.extend(
        [
            "## Implementation Plan",
            f"Actions to outperform incumbents in **{top_niche}**:",
        ]
    )
    for action in recommended_actions:
        brief_lines.append(f"- {action}")

    brief_lines.extend(
        [
            "",
            "## Artifacts",
            f"- Metrics CSV: `{metrics_path}`",
            f"- BERTopic Summary CSV: `{topics_path}`",
            f"- Grievance JSON: `{grievances_path}`",
            f"- Matrix Plot: `{matrix_plot_path}`",
        ]
    )

    brief_path.write_text("\n".join(brief_lines), encoding="utf-8")

    print(f"Scope: {scope_label}")
    print(f"Businesses in scope: {len(business_ids)}")
    print(f"Reviews in scope (pre-pandemic): {len(reviews)}")
    print(f"Recommendation: {recommendation}")
    print(f"Decision brief written to: {brief_path}")


if __name__ == "__main__":
    main()
