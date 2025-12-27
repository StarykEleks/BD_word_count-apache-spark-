import pytest
from pyspark.sql import SparkSession

from amazon_reviews_wordcount import normalize_text, tokenize_and_remove_stopwords, word_count


@pytest.fixture(scope="session")
def spark():
    s = (SparkSession.builder
         .master("local[2]")
         .appName("pytest-amazon-wordcount")
         .getOrCreate())
    yield s
    s.stop()


def test_normalize_text_basic(spark):
    df = spark.createDataFrame(
        [("Hello, WORLD!!!",), (None,), ("  Spark\tis  great. ",)],
        ["reviews.text"]
    )
    out = normalize_text(df, "reviews.text").select("normalized").collect()
    assert out[0]["normalized"] == "hello world"
    assert out[1]["normalized"] == ""
    assert out[2]["normalized"] == "spark is great"


def test_tokenize_stopwords_removed(spark):
    df = spark.createDataFrame(
        [("this is a good product and a good price",)],
        ["normalized"]
    )
    processed = tokenize_and_remove_stopwords(df)
    tokens = processed.select("filtered_tokens").collect()[0]["filtered_tokens"]
    # common stopwords like "this", "is", "a", "and" should be removed
    assert "good" in tokens
    assert "product" in tokens
    assert "price" in tokens
    assert "is" not in tokens
    assert "and" not in tokens


def test_word_count(spark):
    df = spark.createDataFrame(
        [(["good", "product", "good"],), (["product"],)],
        ["filtered_tokens"]
    )
    counts = word_count(df).orderBy("word").collect()
    assert counts[0]["word"] == "good" and counts[0]["count"] == 2
    assert counts[1]["word"] == "product" and counts[1]["count"] == 2
