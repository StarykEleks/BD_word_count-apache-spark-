#!/usr/bin/env python3
"""
Amazon Product Reviews - Word Count Analysis (PySpark)

What it does:
- Loads a CSV of Amazon product reviews
- Extracts the review text column
- Cleans text (lowercase, remove punctuation)
- Tokenizes into words
- Removes stopwords
- Counts word frequency and prints top N

Run:
  spark-submit amazon_reviews_wordcount.py --input ./review.csv --top_n 20 --text_col reviews.text

Notes:
- If your dataset uses a different column name, pass --text_col.
- Works with large datasets (distributed Spark transformations; no collect except top N output).
"""

from __future__ import annotations

import argparse
from typing import Optional, List

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.ml.feature import Tokenizer, StopWordsRemover


def build_spark(app_name: str = "AmazonReviewsWordCount") -> SparkSession:
    return (
        SparkSession.builder
        .appName(app_name)
        .getOrCreate()
    )


def load_reviews_csv(spark: SparkSession, path: str) -> DataFrame:
    # header=True + multiLine option makes it more resilient to quotes/newlines in reviews
    return (
        spark.read
        .option("header", "true")
        .option("multiLine", "true")
        .option("escape", "\"")
        .option("quote", "\"")
        .csv(path)
    )



def normalize_text(df, text_col: str, out_col: str = "normalized"):
    col_expr = F.col(f"`{text_col}`")

    return (
        df
        .withColumn(text_col, F.coalesce(col_expr, F.lit("")))
        .withColumn(out_col, F.lower(col_expr))
        .withColumn(out_col, F.regexp_replace(F.col(out_col), r"[^a-z0-9\s]", " "))
        .withColumn(out_col, F.regexp_replace(F.col(out_col), r"\s+", " "))
        .withColumn(out_col, F.trim(F.col(out_col)))
    )

def tokenize_and_remove_stopwords(
    df: DataFrame,
    text_col: str = "normalized",
    tokens_col: str = "tokens",
    filtered_col: str = "filtered_tokens",
    extra_stopwords: Optional[List[str]] = None,
) -> DataFrame:
    """
    Tokenize on whitespace and remove stopwords using Spark ML.
    """
    tok = Tokenizer(inputCol=text_col, outputCol=tokens_col)
    df_tok = tok.transform(df)

    stopwords = StopWordsRemover.loadDefaultStopWords("english")
    if extra_stopwords:
        stopwords = list(set(stopwords) | set(extra_stopwords))

    remover = StopWordsRemover(
        inputCol=tokens_col,
        outputCol=filtered_col,
        stopWords=stopwords,
        caseSensitive=False,
    )
    return remover.transform(df_tok)


def word_count(df: DataFrame, tokens_col: str = "filtered_tokens") -> DataFrame:
    """
    Explode tokens -> groupBy word -> count, removing empty tokens.
    """
    return (
        df
        .select(F.explode(F.col(tokens_col)).alias("word"))
        .where(F.length(F.col("word")) > 0)
        .groupBy("word")
        .count()
    )


def main():
    parser = argparse.ArgumentParser(description="Amazon Reviews Word Count (PySpark)")
    parser.add_argument("--input", required=True, help="Path to CSV file (e.g., review.csv)")
    parser.add_argument("--text_col", default="reviews.text", help="Column containing review text")
    parser.add_argument("--top_n", type=int, default=20, help="Top N words to output")
    parser.add_argument("--min_len", type=int, default=2, help="Filter out words shorter than this length")
    parser.add_argument("--extra_stopwords", default="", help="Comma-separated extra stopwords (optional)")
    args = parser.parse_args()

    extra = [w.strip().lower() for w in args.extra_stopwords.split(",") if w.strip()] or None

    spark = build_spark()
    try:
        df = load_reviews_csv(spark, args.input)

        if args.text_col not in df.columns:
            raise ValueError(
                f"Column '{args.text_col}' not found. Available columns: {df.columns}"
            )

        df_norm = normalize_text(df, args.text_col, out_col="normalized")
        df_proc = tokenize_and_remove_stopwords(df_norm, extra_stopwords=extra)

        counts = word_count(df_proc, tokens_col="filtered_tokens") \
            .where(F.length(F.col("word")) >= F.lit(args.min_len)) \
            .orderBy(F.desc("count"), F.asc("word"))

        print("\nWord | Count")
        print("--------------")
        for row in counts.limit(args.top_n).collect():
            print(f"{row['word']} | {row['count']}")

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
