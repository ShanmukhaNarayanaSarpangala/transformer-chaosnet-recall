import numpy as np
import string
import os

class NotebookFunctionalNetwork:
    def __init__(self, q_init=0.34):
        # Base state matching the "q =" initialization logic on your notebook page
        self.q_base = q_init
        
        # Knowledge Graph Lexicon grounded exactly from your notebook examples
        self.knowledge_lexicon = {
            "reva": {"id": 1, "weights": [2, 7]},
            "is": {"id": 2, "weights": [9, 10]},
            "established": {"id": 3, "weights": [11]},
            "in": {"id": 4, "weights": []},
            "2009": {"id": 5, "weights": [12, 13]},
            "bengaluru": {"id": 6, "weights": [6]},
            "private": {"id": 7, "weights": [7, 8]},
            "university": {"id": 8, "weights": [20, 40]}
        }

    def _preprocess_and_tokenize(self, text_content):
        """Cleans input and breaks text into standard individual tokens."""
        translator = str.maketrans('', '', string.punctuation)
        clean_text = text_content.translate(translator).lower()
        return clean_text.split()

    def _delta_w(self, word):
        """
        Fixed high-resolution index lookup. Uses a cumulative ASCII sum 
        to prevent collision overlap between unrelated words.
        """
        if word in self.knowledge_lexicon:
            return float(self.knowledge_lexicon[word]["id"])
        
        # NEW FIX: Sum up character ASCII values directly to maximize variance
        # This ensures "tastes" and "institution" diverge completely.
        return float(sum(ord(c) for c in word))

    def _delta_w_with_state(self, word, x_state):
        """
        Implements the notebook's conditional function: delta(w_i | x_j).
        Calculates a state-dependent weight variant based on context intersection.
        """
        base_val = self._delta_w(word)
        # Apply state parameter tracking logic
        state_modifier = sum(self.knowledge_lexicon.get(x_state, {}).get("weights", [1]))
        return base_val * 0.1 + (state_modifier % 10)

    def _compute_derivative_step(self, val_current, val_target, delta_t=1.0):
        """
        Implements Equation 1 & 2 from your notebook's mathematical proofs:
        [ delta(P_i) \oplus delta(q_j) ] / delta_t
        Uses standard bitwise XOR representation scaled by delta_t.
        """
        if delta_t == 0:
            delta_t = 1.0
        # Cast values to integers for the XOR operator representation
        xor_result = int(val_current) ^ int(val_target)
        return float(xor_result) / delta_t

    def evaluate_hidden_layer(self, tokens):
        """
        Implements the continuous hidden layer workflow shown in your notebook's node diagram:
        Loops through statements and compiles localized sums (Sum H_i x_j).
        """
        hidden_states = []
        # Simulate delta_t as sequential array position differences
        for idx in range(len(tokens) - 1):
            w_current = tokens[idx]
            w_next = tokens[idx + 1]
            
            val_a = self._delta_w(w_current)
            val_b = self._delta_w(w_next)
            
            # Continuous gradient evaluation tracking
            step_derivative = self._compute_derivative_step(val_a, val_b, delta_t=float(idx + 1))
            hidden_states.append(step_derivative)
            
        return np.array(hidden_states, dtype=np.float64)

    def relationship_matrix_evaluation(self, file_path_1, file_path_2):
        """
        Main matching tracking engine: Implements the 'Correlation Matrix Evaluation'
        and 'Consolidated Statement and Weights Logic' from your notebook diagram.
        """
        try:
            with open(file_path_1, "r", encoding="utf-8") as f1, \
                open(file_path_2, "r", encoding="utf-8") as f2:
                text_1 = f1.read().strip()
                text_2 = f2.read().strip()
        except FileNotFoundError as e:
            print(f"File loading failure: {e}")
            return None

        tokens_1 = self._preprocess_and_tokenize(text_1)
        tokens_2 = self._preprocess_and_tokenize(text_2)

        print("\n==================================================")
        print("   Notebook Custom Functional Architecture Eng    ")
        print("==================================================")
        
        # Execute Hidden Layer Node evaluations
        hidden_vector_1 = self.evaluate_hidden_layer(tokens_1)
        hidden_vector_2 = self.evaluate_hidden_layer(tokens_2)

        # Implements the matching summation matrix equation from notebook page 2:
        # Sum [ delta(w_j | x_i) -> delta(w_k | x_i) ]
        min_len = min(len(tokens_1), len(tokens_2))
        alignment_scores = []
        
        print("--- Iterative Functional Matrix Alignment ---")
        for i in range(min_len - 1):
            t1_word = tokens_1[i]
            t2_word = tokens_2[i]
            context_anchor = tokens_1[i+1] # Using forward sequence token as state anchor
            
            score_1 = self._delta_w_with_state(t1_word, context_anchor)
            score_2 = self._delta_w_with_state(t2_word, context_anchor)
            
            # Check for conditional state change rule: "if (Establish) -> (Private University)"
            is_established = (t1_word == "established" or t2_word == "established")
            is_private_uni = ("private" in [t1_word, t2_word] or "university" in [t1_word, t2_word])
            
            # Apply dynamic scalar modifier if conditional logic path is triggered
            modifier = 1.5 if (is_established and is_private_uni) else 1.0
            
            # Calculate cross difference
            pairwise_similarity = 1.0 / (1.0 + abs(score_1 - score_2)) * modifier
            alignment_scores.append(pairwise_similarity)
            
            print(f"Step {i+1}: Node ['{t1_word}'] vs Node ['{t2_word}'] -> Similarity: {pairwise_similarity:.4f}")

        # Final global calculation
        overall_document_score = np.mean(alignment_scores) if alignment_scores else 0.0
        print("--------------------------------------------------")
        print(f"Overall Relationship Matrix Evaluation Score: {overall_document_score:.4f}\n")
        return overall_document_score

if __name__ == "__main__":
    pipeline = NotebookFunctionalNetwork()
    
    print("==================================================")
    print("   Notebook Custom Functional Architecture Eng    ")
    print("==================================================")
    
    file_path_1 = input("Please enter the path/name for File 1 (e.g., t1.txt): ").strip()
    file_path_2 = input("Please enter the path/name for File 2 (e.g., t2.txt): ").strip()
    print("--------------------------------------------------")
    
    if os.path.exists(file_path_1) and os.path.exists(file_path_2):
        pipeline.relationship_matrix_evaluation(file_path_1, file_path_2)
    else:
        print("Execution Error: One or both of the specified files could not be found.")
        print("Please check your spelling and make sure they are in your current folder directory.")