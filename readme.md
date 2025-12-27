# Amazon Reviews Word Count (PySpark)

## Description
This project performs word count analysis on Amazon product reviews using Apache Spark.
The application cleans text, removes punctuation and stopwords, and outputs the most frequent words.

The analysis is performed on the `content` column.

## Requirements
- Python 3.11
- Apache Spark (via PySpark)

Install dependencies:
```bash
pip install -r requirements.txt




python3 -m venv venv
source venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
python -m pytest -q 


spark-submit amazon_reviews_wordcount.py \
  --input review.csv \
  --text_col content \
  --top_n 20