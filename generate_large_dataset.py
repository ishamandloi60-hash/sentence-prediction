import pandas as pd

def generate_large_dataset(input_file, output_file, multiplier=1000):
    df = pd.read_csv(input_file)
    large_df = pd.concat([df] * multiplier, ignore_index=True)
    large_df.to_csv(output_file, index=False)
    print(f"Generated large dataset with {len(large_df)} rows at {output_file}")

if __name__ == "__main__":
    generate_large_dataset('data/very_large_sentences.csv', 'data/very_large_sentences_large.csv', multiplier=1000)
