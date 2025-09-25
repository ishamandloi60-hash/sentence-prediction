import pandas as pd
import csv
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer('all-MiniLM-L6-v2')

def predict_nsp(sentence_a, sentence_b, threshold=0.45):
    embeddings = model.encode([sentence_a, sentence_b])
    sim = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
    if sim >= threshold:
        prediction = "Sentence B follows Sentence A"
    else:
        prediction = "Sentence B does NOT follow Sentence A"
    return sim, prediction

import os

import argparse

def process_all_pairs(input_csv, output_csv, threshold=0.45):
    if not os.path.exists(input_csv):
        print(f"Error: Input CSV file '{input_csv}' not found.")
        return
    try:
        df = pd.read_csv(input_csv, quoting=csv.QUOTE_MINIMAL)
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        return
    results = []
    for _, row in df.iterrows():
        sentence_a = row.get('Sentence A', '')
        sentence_b = row.get('Sentence B', '')
        # Handle edge cases: empty sentences
        if not isinstance(sentence_a, str) or not isinstance(sentence_b, str):
            print(f"Warning: Non-string sentence detected, skipping row: {row}")
            continue
        if sentence_a.strip() == '' or sentence_b.strip() == '':
            print(f"Warning: Empty sentence detected, skipping row: {row}")
            continue
        # Truncate very long sentences for performance (optional)
        max_len = 512
        if len(sentence_a) > max_len:
            sentence_a = sentence_a[:max_len]
        if len(sentence_b) > max_len:
            sentence_b = sentence_b[:max_len]
        sim, pred = predict_nsp(sentence_a, sentence_b, threshold)
        results.append({
            'Sentence A': sentence_a,
            'Sentence B': sentence_b,
            'Similarity': sim,
            'Prediction': pred
        })
    results_df = pd.DataFrame(results)
    results_df.to_csv(output_csv, index=False)
    print(f"Results saved to {output_csv}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Process sentence pairs with NSP model.')
    parser.add_argument('--input_csv', type=str, default='data/sentences_fixed.csv', help='Input CSV file path')
    parser.add_argument('--output_csv', type=str, default='results.csv', help='Output CSV file path')
    parser.add_argument('--threshold', type=float, default=0.45, help='Similarity threshold for prediction')
    args = parser.parse_args()
    process_all_pairs(args.input_csv, args.output_csv, args.threshold)
