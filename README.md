# Sentence Pair Similarity and Prediction

This project provides a Python script to process sentence pairs from a CSV file, compute similarity scores using a SentenceTransformer model, and predict whether Sentence B follows Sentence A based on a configurable threshold.

## Features

- Load sentence pairs from CSV with columns: `Sentence A`, `Sentence B`, and `Label`.
- Compute cosine similarity between sentence embeddings.
- Predict if Sentence B follows Sentence A using a threshold (default 0.45).
- Save results including similarity scores and predictions to a new CSV file.
- Robust error handling for missing files and malformed data.
- Handles edge cases like empty or non-string sentences gracefully.
- Supports threshold tuning via command-line arguments.
- Tested on small and large datasets (up to 10,000+ rows).
- Includes thorough testing for correctness and performance.

## Usage

1. Prepare your input CSV file with columns: `Sentence A`, `Sentence B`, `Label`.
2. Run the processing script:

```bash
python process_all_pairs.py --input_csv data/sentences_fixed.csv --output_csv results.csv --threshold 0.45
```

3. The output CSV will contain the original sentences, similarity scores, and predictions.

## Testing

- Run `test_process_all_pairs.py` to execute tests covering:
  - Threshold variations (0.4, 0.45, 0.5)
  - Edge cases (empty, long, special characters)
  - Missing file error handling
- Performance tested on datasets with 10,000+ rows.

## Dependencies

- Python 3.7+
- pandas
- sentence-transformers
- scikit-learn

Install dependencies with:

```bash
pip install -r requirements.txt
```

## Notes

- Ensure your CSV fields containing commas are properly quoted.
- Adjust the threshold parameter to tune prediction sensitivity.

## Contact

For questions or issues, please contact the maintainer.
