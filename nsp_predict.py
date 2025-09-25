from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer('all-MiniLM-L6-v2')

def predict_nsp(sentence_a, sentence_b):
    embeddings = model.encode([sentence_a, sentence_b])
    sim = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
    print(f"Similarity: {sim}")
    if sim > 0.5:
        return "Sentence B follows Sentence A"
    else:
        return "Sentence B does NOT follow Sentence A"
