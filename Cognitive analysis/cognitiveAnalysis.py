import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def read_text_file(filepath):
    """Reads the content of a text file locally within the workspace."""
    try:
        with open(filepath, 'r', encoding='utf-8') as file:
            return file.read()
    except FileNotFoundError:
        return None

def preprocess_text(text):
    """Converts text to lowercase and removes punctuation for clean comparison."""
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text

def get_similarity_score(file1_path, file2_path):
    text1 = read_text_file(file1_path)
    text2 = read_text_file(file2_path)
    if text1 is None:
        print(f"Error: Could not find '{file1_path}'. Make sure it is in this folder.")
        return None
    if text2 is None:
        print(f"Error: Could not find '{file2_path}'. Make sure it is in this folder.")
        return None
    text1_clean = preprocess_text(text1)
    text2_clean = preprocess_text(text2)
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform([text1_clean, text2_clean])
    similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])
    return similarity[0][0]
if __name__ == "__main__":
    print("=" * 40)
    print("   LOCAL NLP SIMILARITY MAPPING TOOL   ")
    print("=" * 40)
    file1 = input("Enter exactly the name of File 1 (e.g., essay1.txt): ").strip()
    file2 = input("Enter exactly the name of File 2 (e.g., essay2.txt): ").strip()
    
    print("\nExtracting vectors and computing cosine angle...")
    score = get_similarity_score(file1, file2)
    
    if score is not None:
        print(f"\n" + "-" * 30)
        print(f"Comparison: {file1} <---> {file2}")
        print(f"Cosine Similarity: {score:.4f}")
        print(f"Overlap Ratio:     {score * 100:.2f}%")
        print("-" * 30)