# app.py
import sys
from nsp_predict import predict_nsp

print("Next Sentence Prediction (NSP) Project")

if len(sys.argv) == 3:
    sentence_a = sys.argv[1]
    sentence_b = sys.argv[2]
else:
    sentence_a = input("Enter Sentence A: ")
    sentence_b = input("Enter Sentence B: ")

result = predict_nsp(sentence_a, sentence_b)
print("Result:", result)
