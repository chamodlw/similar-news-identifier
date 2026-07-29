import csv
from sentence_transformers import SentenceTransformer, util

from word_similarity import apply_word_boost

def main():
    csv_file = "sinhala_test_dataset.csv"
    print(f"Loading pre-trained model 'sinhala_sbert_trained'...")
    try:
        model = SentenceTransformer("sinhala_sbert_trained")
        print("✅ Model loaded!\n")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return

    try:
        with open(csv_file, mode='r', encoding='utf-8') as f:
            reader = csv.reader(f)
            header = next(reader, None)
            
            if header is None:
                print("❌ CSV file is empty.")
                return

            # Guess columns, default to first two
            s1_idx, s2_idx = 0, 1
            for i, h in enumerate(header):
                h_lower = h.lower()
                if h_lower in ['sentence1', 'text1', 's1', 'sentence_1', 'news1']:
                    s1_idx = i
                elif h_lower in ['sentence2', 'text2', 's2', 'sentence_2', 'news2']:
                    s2_idx = i

            print(f"Reading sentences from columns: '{header[s1_idx]}' and '{header[s2_idx]}'\n")
            print(f"{'Row':<5} | {'Score':<8} | {'Prediction':<15} | Sentence 1 Snippet")
            print("─" * 75)

            for row_idx, row in enumerate(reader, start=1):
                if len(row) <= max(s1_idx, s2_idx):
                    continue # Skip empty or malformed rows
                    
                s1 = row[s1_idx]
                s2 = row[s2_idx]

                # Calculate similarity, boosted with word-level overlap
                e1 = model.encode(s1)
                e2 = model.encode(s2)
                raw_score = util.cos_sim(e1, e2).item()
                score = round(apply_word_boost(raw_score, s1, s2), 4)

                # Predict logic (same thresholds as the interactive version)
                if score >= 0.75:
                    prediction = "✅ SAME"
                elif score >= 0.50:
                    prediction = "⚠️ RELATED"
                else:
                    prediction = "❌ DIFFERENT"
                
                snippet = (s1[:35] + '...') if len(s1) > 35 else s1
                print(f"{row_idx:<5} | {score:<8.4f} | {prediction:<15} | {snippet}")

    except FileNotFoundError:
        print(f"❌ File '{csv_file}' not found. Please make sure it's in the same directory.")
    except Exception as e:
        print(f"❌ Error reading '{csv_file}': {e}")

if __name__ == "__main__":
    main()
