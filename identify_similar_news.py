import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from word_similarity import apply_word_boost

def calculate_two_sentence_similarity():
    print("Please enter the first Sinhala sentence:")
    sentence1 = input("> ")
    
    if not sentence1.strip():
        print("Sentence cannot be empty. Exiting.")
        return

    print("\nPlease enter the second Sinhala sentence:")
    sentence2 = input("> ")

    if not sentence2.strip():
        print("Sentence cannot be empty. Exiting.")
        return

    sentences = [sentence1, sentence2]

    print("\nLoading pre-trained model 'distiluse-base-multilingual-cased-v1'...")
    # Load the pre-trained multilingual model
    model = SentenceTransformer('distiluse-base-multilingual-cased-v1')

    print("Generating embeddings for the sentences...")
    # Generate embeddings for the sentences
    embeddings = model.encode(sentences)

    print("Calculating cosine similarity...")
    # Compute the similarity between the two sentences
    similarity_matrix = cosine_similarity(embeddings)
    
    # Since there are only 2 sentences, the similarity score is at [0][1]
    # Boost with word-level (rare-word/entity) overlap, capped at 1.0
    score = apply_word_boost(similarity_matrix[0][1], sentence1, sentence2)

    print("\n" + "="*50)
    print(f"Similarity Score: {score:.4f}")
    if score >= 0.9:
        print("Analysis: These sentences belong to the same news event.")
    else:
        print("Analysis: These sentences do NOT belong to the same news event.")
    print("="*50 + "\n")

if __name__ == "__main__":
    calculate_two_sentence_similarity()
