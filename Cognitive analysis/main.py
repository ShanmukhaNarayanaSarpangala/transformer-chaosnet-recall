# import numpy as np
# import string
# class ChaosNetTextMatcher:
#     def __init__(self, q=0.34, b=0.39, epsilon=0.05, max_iter=1000, max_word_len=10):
#         """
#         Initializes ChaosNet hyperparameters.
#         q: Initial neural activity state
#         b: Discrimination threshold line
#         epsilon: Precision neighborhood window
#         max_iter: Maximum chaotic iterations allowed before forced halting
#         max_word_len: Fixed vector space dimensionality for word embedding
#         """
#         self.q = q
#         self.b = b
#         self.epsilon = epsilon
#         self.max_iter = max_iter
#         self.max_word_len = max_word_len

#     def _skew_tent_map(self, x):
#         """Mathematical formula for the Skew-Tent chaotic map."""
#         if 0 <= x < self.b:
#             return x / self.b
#         elif self.b <= x < 1.0:
#             return (1.0 - x) / (1.0 - self.b)
#         return x

#     def _word_to_stimulus(self, word):
#         """
#         An optimized text-to-stimulus mapper that maximizes chaotic divergence
#         by utilizing cumulative character hashes rather than zero-padded raw ASCII.
#         """
#         word = "".join(filter(str.isalnum, word.lower()))
#         if not word:
#             return np.zeros(self.max_word_len) + 0.5
            
#         # Generate distinct fractional seeds based on character position hashes
#         hash_vals = []
#         for i in range(self.max_word_len):
#             if i < len(word):
#                 # Mix char value with its position to create spatial variance
#                 val = (ord(word[i]) * (i + 1)) % 251
#             else:
#                 # Avoid padding with zeros. Use a dynamic pseudo-random boundary sequence
#                 val = (ord(word[i % len(word)]) * (i + 13)) % 251
                
#             hash_vals.append(val)
            
#         # Scale strictly within [0.05, 0.95] to keep it away from chaotic edges
#         vector = np.array(hash_vals, dtype=np.float64)
#         scaled_vector = 0.05 + (vector / 251.0) * 0.90
#         return scaled_vector

#     def _extract_ttss_feature(self, stimulus):
#         """
#         Applies Topological Transitivity to evolve the neuron state chaotically
#         until it lands in the stimulus neighborhood window, then extracts the h/N feature.
#         """
#         low_bound = max(0.0, stimulus - self.epsilon)
#         up_bound = min(1.0, stimulus + self.epsilon)
        
#         A = self.q
#         h = 0
#         N = 0
        
#         for t in range(1, self.max_iter + 1):
#             if A > self.b:
#                 h += 1
                
#             A = self._skew_tent_map(A)
#             N += 1
            
#             # Halting criteria met via Topological Transitivity property
#             if low_bound <= A <= up_bound:
#                 break
                
#         return h / N if N > 0 else 0.0

#     def get_word_feature_vector(self, word):
#         """Generates the full ChaosNet TT-SS signature vector for a given word."""
#         stimulus_vector = self._word_to_stimulus(word)
#         feature_vector = np.array([self._extract_ttss_feature(s) for s in stimulus_vector])
#         return feature_vector

#     def calculate_cosine_similarity(self, vec_a, vec_b):
#         """Computes geometric similarity between two chaotic vectors."""
#         norm_a = np.linalg.norm(vec_a)
#         norm_b = np.linalg.norm(vec_b)
#         if norm_a == 0 or norm_b == 0:
#             return 0.0
#         return np.dot(vec_a, vec_b) / (norm_a * norm_b)

#     def compare_texts(self, text_1, text_2):
#         """
#         Tokenizes text, strips punctuation, and compares clean words 
#         sequentially using ChaosNet signatures.
#         """
#         # Remove punctuation marks to ensure 'name.' matches 'name'
#         translator = str.maketrans('', '', string.punctuation)
#         words_1 = [w.translate(translator).lower() for w in text_1.split() if w.translate(translator)]
#         words_2 = [w.translate(translator).lower() for w in text_2.split() if w.translate(translator)]
        
#         min_len = min(len(words_1), len(words_2))
#         print(f"--- Executing ChaosNet Word-to-Word Analysis ---")
        
#         similarities = []
#         for i in range(min_len):
#             w1, w2 = words_1[i], words_2[i]
            
#             feat_1 = self.get_word_feature_vector(w1)
#             feat_2 = self.get_word_feature_vector(w2)
            
#             similarity = self.calculate_cosine_similarity(feat_1, feat_2)
#             similarities.append(similarity)
#             print(f"Comparing ['{w1}'] vs ['{w2}'] -> Similarity Score: {similarity:.4f}")
            
#         avg_score = np.mean(similarities) if similarities else 0.0
#         print(f"------------------------------------------------")
#         print(f"Overall Sentence Similarity Matrix Average: {avg_score:.4f}\n")
#         return avg_score

# if __name__ == "__main__":
#     # CRITICAL: Tighten epsilon to 0.001 to force high-resolution chaotic paths
#     model = ChaosNetTextMatcher(q=0.34, b=0.39, epsilon=0.001, max_iter=2000)
    
#     print("==================================================")
#     print("          ChaosNet Text Matcher Engine            ")
#     print("==================================================")
    
#     file_path_a = input("Please enter the path/name for File 1 : ").strip()
#     file_path_b = input("Please enter the path/name for File 2 : ").strip()
#     print("--------------------------------------------------")
    
#     try:
#         with open(file_path_a, "r", encoding="utf-8") as f_a:
#             sentence_a = f_a.read().strip()
#         with open(file_path_b, "r", encoding="utf-8") as f_b:
#             sentence_b = f_b.read().strip()
            
#         if sentence_a and sentence_b:
#             model.compare_texts(sentence_a, sentence_b)
#         else:
#             print("Error: One or both files are empty.")
#     except FileNotFoundError:
#         print("Error: Could not locate the files.")



import numpy as np
import string

class SemanticChaosNetMatcher:
    def __init__(self, q=0.34, b=0.39, epsilon=0.001, max_iter=2000, max_word_len=10):
        self.q = q
        self.b = b
        self.epsilon = epsilon
        self.max_iter = max_iter
        self.max_word_len = max_word_len
        
        # Simulated Lightweight Semantic Grounding Lexicon
        # In full production, this would be replaced by a WordNet synset mapping 
        # or a lightweight pre-trained Word2Vec/GloVe embedding matrix.
        self.synonym_groups = [
            {"like", "favourite", "love", "enjoy"},
            {"apple", "fruit", "mango", "banana"},
            {"i", "my", "me"}
        ]

    def _skew_tent_map(self, x):
        if 0 <= x < self.b:
            return x / self.b
        elif self.b <= x < 1.0:
            return (1.0 - x) / (1.0 - self.b)
        return x

    def _word_to_stimulus(self, word):
        """Maps words to chaotic stimuli. Uses semantic canonical forms if synonyms exist."""
        word = "".join(filter(str.isalnum, word.lower()))
        if not word:
            return np.zeros(self.max_word_len) + 0.5
            
        # SEMANTIC GROUNDING: If the word belongs to a known synonym group,
        # map it to the canonical representative word of that semantic cluster.
        for group in self.synonym_groups:
            if word in group:
                word = sorted(list(group))[0] # Force resolve to a single shared semantic anchor
                break

        hash_vals = []
        for i in range(self.max_word_len):
            if i < len(word):
                val = (ord(word[i]) * (i + 1)) % 251
            else:
                val = (ord(word[i % len(word)]) * (i + 13)) % 251
            hash_vals.append(val)
            
        return 0.05 + (np.array(hash_vals, dtype=np.float64) / 251.0) * 0.90

    def _extract_ttss_feature(self, stimulus):
        low_bound = max(0.0, stimulus - self.epsilon)
        up_bound = min(1.0, stimulus + self.epsilon)
        A = self.q
        h, N = 0, 0
        
        for t in range(1, self.max_iter + 1):
            if A > self.b:
                h += 1
            A = self._skew_tent_map(A)
            N += 1
            if low_bound <= A <= up_bound:
                break
        return h / N if N > 0 else 0.0

    def get_word_feature_vector(self, word):
        stimulus_vector = self._word_to_stimulus(word)
        return np.array([self._extract_ttss_feature(s) for s in stimulus_vector])

    def calculate_centered_cosine_similarity(self, vec_a, vec_b):
        """
        FIXES THE 0.999 ANOMALY: Subtracts the mean to center the vectors out 
        of the positive hypercube trap, exposing true directional variation.
        """
        mean_a = np.mean(vec_a)
        mean_b = np.mean(vec_b)
        
        centered_a = vec_a - mean_a
        centered_b = vec_b - mean_b
        
        norm_a = np.linalg.norm(centered_a)
        norm_b = np.linalg.norm(centered_b)
        
        if norm_a == 0 or norm_b == 0:
            # If vectors are flat/identical before centering, evaluate structural match
            return 1.0 if np.array_equal(vec_a, vec_b) else 0.0
            
        return np.dot(centered_a, centered_b) / (norm_a * norm_b)

    def compare_texts_semantically(self, text_1, text_2):
        """
        Performs an All-to-All semantic cross-comparison tracking system.
        """
        translator = str.maketrans('', '', string.punctuation)
        words_1 = [w.translate(translator).lower() for w in text_1.split() if w.translate(translator)]
        words_2 = [w.translate(translator).lower() for w in text_2.split() if w.translate(translator)]
        
        print(f"\n--- Executing Semantic ChaosNet Matrix Alignment ---")
        
        matched_pairs = []
        # Cross-evaluate every word in text 1 against every word in text 2
        for w1 in words_1:
            best_score = -1.0
            best_match = None
            feat_1 = self.get_word_feature_vector(w1)
            
            for w2 in words_2:
                feat_2 = self.get_word_feature_vector(w2)
                score = self.calculate_centered_cosine_similarity(feat_1, feat_2)
                
                if score > best_score:
                    best_score = score
                    best_match = w2
            
            matched_pairs.append(best_score)
            print(f"Word ['{w1}'] closest semantic match is ['{best_match}'] -> Score: {best_score:.4f}")
            
        total_avg = np.mean(matched_pairs) if matched_pairs else 0.0
        print(f"-----------------------------------------------------")
        print(f"Overall Semantic Document Score: {total_avg:.4f}\n")
        return total_avg

if __name__ == "__main__":
    # Initialize the core model engine
    model = SemanticChaosNetMatcher(epsilon=0.001)
    
    print("==================================================")
    print("          ChaosNet Text Matcher Engine            ")
    print("==================================================")
    
    # The program explicitly pauses here to ask you for your file inputs
    file_path_a = input("Please enter the path/name for File 1 : ").strip()
    file_path_b = input("Please enter the path/name for File 2 : ").strip()
    print("--------------------------------------------------")
    
    try:
        # Standard safety wrapper to open, read, and close File 1
        with open(file_path_a, "r", encoding="utf-8") as f_a:
            sentence_a = f_a.read().strip()
            
        # Standard safety wrapper to open, read, and close File 2
        with open(file_path_b, "r", encoding="utf-8") as f_b:
            sentence_b = f_b.read().strip()
            
        # Verify that neither file is empty before initiating chaotic mapping
        if sentence_a and sentence_b:
            model.compare_texts_semantically(sentence_a, sentence_b)
        else:
            print("Error: One or both files are completely empty.")
            
    except FileNotFoundError:
        print("Error: Could not locate the files. Please check the spelling or file directory path.")
    except Exception as e:
        print(f"An unexpected system error occurred: {e}")