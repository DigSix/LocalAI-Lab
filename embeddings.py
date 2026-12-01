import ollama
import math

texts = [
    "My car is very fast.",
    "My automobile has high speed.",
    "I like cooking pasta.",
]

response = ollama.embed(model="nomic-embed-text", input=texts)

embeddings = response["embeddings"]

for text, vector in zip(texts, embeddings):
    print(f"\nText: {text}")
    print(f"Dimensions: {len(vector)}")
    print(f"First 10 values: {vector[:10]}")


def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))

    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))

    return dot / (norm_a * norm_b)


for i in range(len(embeddings)):
    for j in range(i + 1, len(embeddings)):
        score = cosine_similarity(embeddings[i], embeddings[j])

        print(f"{i} vs {j}: {score:.4f}")
