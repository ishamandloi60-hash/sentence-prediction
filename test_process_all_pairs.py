import os
import pandas as pd
from process_all_pairs import process_all_pairs

def create_test_csv(filename, rows):
    df = pd.DataFrame(rows)
    df.to_csv(filename, index=False)

def test_thresholds():
    rows = [
        {"Sentence A": "Hello world", "Sentence B": "Hello world", "Label": 1},
        {"Sentence A": "Hello world", "Sentence B": "Goodbye world", "Label": 0},
    ]
    test_file = "test_threshold.csv"
    create_test_csv(test_file, rows)
    for threshold in [0.4, 0.45, 0.5]:
        output_file = f"results_threshold_{threshold}.csv"
        print(f"Testing threshold: {threshold}")
        process_all_pairs(test_file, output_file, threshold)
        df = pd.read_csv(output_file)
        print(df)

def test_edge_cases():
    rows = [
        {"Sentence A": "", "Sentence B": "Non-empty", "Label": 0},
        {"Sentence A": "Non-empty", "Sentence B": "", "Label": 0},
        {"Sentence A": " " * 1000, "Sentence B": "Non-empty", "Label": 0},
        {"Sentence A": "Non-empty", "Sentence B": " " * 1000, "Label": 0},
        {"Sentence A": "Special chars !@#$%^&*()", "Sentence B": "Special chars !@#$%^&*()", "Label": 1},
        {"Sentence A": "Long sentence " * 100, "Sentence B": "Long sentence " * 100, "Label": 1},
    ]
    test_file = "test_edge_cases.csv"
    create_test_csv(test_file, rows)
    output_file = "results_edge_cases.csv"
    process_all_pairs(test_file, output_file)
    df = pd.read_csv(output_file)
    print(df)

def test_missing_file():
    print("Testing missing file handling")
    process_all_pairs("non_existent_file.csv", "output.csv")

if __name__ == "__main__":
    test_thresholds()
    test_edge_cases()
    test_missing_file()
