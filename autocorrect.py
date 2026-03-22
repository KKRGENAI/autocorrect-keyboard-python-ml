# ============================================================
#  Autocorrect Keyboard with Python & Machine Learning
#  Built by: KKR GenAI Innovations
#  Website:  https://kkrgenaiinnovations.com
#  Follow:   https://x.com/kkr_genai_
#            https://www.facebook.com/kkrgenaiinnovations
#            https://www.instagram.com/kkrgenaiinnovations/
#            https://www.linkedin.com/company/kkr-genai-innovations/about/
#  WhatsApp: +1 470-861-6312
#
#  Difficulty : Beginner to Intermediate
#  Topic      : NLP, Probability, String Similarity (Jaccard Distance)
#  Libraries  : textdistance (pip install textdistance)
#               re, collections (built-in — no install needed)
# ============================================================

import re
from collections import Counter
import textdistance


# ============================================================
# SECTION 1 — SAMPLE TEXT (fallback when no file is provided)
# ============================================================

def get_sample_text():
    """
    Returns a built-in sample paragraph.
    This is used automatically when 'sample_text.txt' is not found.
    For better autocorrect accuracy, replace this with a large text file!
    """
    return """
    The quick brown fox jumps over the lazy dog. Nevertheless the fox was
    surprisingly agile and remarkably fast. The dog however was not interested
    in running at all. It was a beautiful afternoon and the sun was shining
    brightly over the green hills. Both animals lived happily in the forest
    nevertheless they sometimes argued about small things.
    The probability of finding such remarkable creatures together is extraordinary.
    Language processing helps computers understand human communication better.
    Machine learning algorithms improve spelling correction automatically over time.
    Python programming language is excellent for natural language processing tasks.
    Autocorrect systems use statistical models to identify the most probable correction.
    Frequency analysis reveals which words appear most commonly in everyday text.
    Happiness is a feeling that everyone wants to experience as often as possible.
    Nevertheless the journey toward happiness requires effort and determination.
    Spelling mistakes happen when people type quickly without careful attention.
    Computers can detect and correct these mistakes using mathematical similarity.
    The algorithm compares bigrams of the misspelled word with every word in vocabulary.
    Words with higher Jaccard similarity scores are ranked as better correction candidates.
    Vocabulary is built from reading large amounts of correctly written text.
    The counter function helps us count how many times each word appears in text.
    Natural language processing is a fascinating area of artificial intelligence.
    Building an autocorrect system teaches us about probability and string comparison.
    Students learning Python can implement autocorrect as a beginner machine learning project.
    """


# ============================================================
# SECTION 2 — LOAD AND PROCESS TEXT INTO VOCABULARY
# ============================================================

def load_vocabulary(filepath="sample_text.txt"):
    """
    Reads a text file and builds a word vocabulary.

    Parameters:
    - filepath : path to a .txt file containing lots of correctly spelled text

    Returns:
    - word_freq_dict : dict { word: count }  — how many times each word appears
    - vocab          : list of unique words  — our autocorrect dictionary

    How it works:
    1. Read the entire text file
    2. Convert all text to lowercase
    3. Extract only alphabetic words (ignore numbers, punctuation)
    4. Count how many times each word appears using Counter
    5. Return the frequency dictionary and list of unique words
    """
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            raw_text = f.read()
        print(f"✅ Text file loaded successfully: {filepath}")
    except FileNotFoundError:
        print(f"⚠️  '{filepath}' not found.")
        print("   Using built-in sample text instead.")
        print("   TIP: Download a free book from https://www.gutenberg.org/")
        print("        and save it as 'sample_text.txt' for better results!\n")
        raw_text = get_sample_text()

    # Step 1: Extract all lowercase words using regular expression
    # r'[a-z]+' means: one or more consecutive lowercase letters
    words = re.findall(r'[a-z]+', raw_text.lower())

    # Step 2: Count word frequencies
    # Counter({'the': 15, 'is': 8, 'fox': 5, ...})
    word_freq_dict = Counter(words)

    # Step 3: Get list of all unique words (our vocabulary)
    vocab = list(word_freq_dict.keys())

    print(f"📚 Vocabulary size  : {len(vocab):,} unique words")
    print(f"📊 Total words read : {sum(word_freq_dict.values()):,}")
    print()

    return word_freq_dict, vocab


# ============================================================
# SECTION 3 — CALCULATE WORD PROBABILITY
# ============================================================

def word_probability(word, word_freq_dict):
    """
    Calculates the probability of a word appearing in the text.

    Formula:
        P(word) = count(word) / total_words_in_text

    Example:
        If "nevertheless" appears 10 times and total words = 50,000
        P("nevertheless") = 10 / 50000 = 0.0002

    Why does this matter?
        More common words = higher probability = better autocorrect candidate.
        "the" has higher probability than "xylophone".
        So if two words have equal similarity, we prefer the more common one.
    """
    total_words = sum(word_freq_dict.values())
    return word_freq_dict.get(word, 0) / total_words


# ============================================================
# SECTION 4 — THE AUTOCORRECT FUNCTION (CORE LOGIC)
# ============================================================

def autocorrect(input_word, vocab, word_freq_dict, top_n=5):
    """
    Given a possibly misspelled word, returns the top N suggestions.

    Algorithm:
    1. Clean the input (lowercase, strip whitespace)
    2. If word is already in vocabulary → no correction needed
    3. For every word in vocabulary, calculate:
       a. Jaccard Similarity using 2-grams (bigrams)
          - Converts both words into sets of 2-character sequences
          - Measures overlap: J(A,B) = |A ∩ B| / |A ∪ B|
       b. Word Probability (how common the word is in text)
       c. Final Score = Jaccard Similarity × Word Probability
    4. Sort all vocabulary words by final score (highest first)
    5. Return top N results

    Parameters:
    - input_word    : the word to correct (string)
    - vocab         : list of correctly spelled words
    - word_freq_dict: {word: count} frequency dictionary
    - top_n         : number of suggestions to return (default: 5)

    Returns:
    - list of tuples: [(word, similarity, probability, score), ...]
    """
    input_word = input_word.lower().strip()

    # Check if word is already correctly spelled
    if input_word in vocab:
        print(f"\n✅ '{input_word}' is already a correctly spelled word!")
        prob = word_probability(input_word, word_freq_dict)
        return [(input_word, 1.0, round(prob, 6), round(prob, 8))]

    print(f"\n🔍 Finding corrections for: '{input_word}' ...")

    similarities = []

    for vocab_word in vocab:
        # -------------------------------------------------------
        # JACCARD SIMILARITY with 2-grams (bigrams)
        # qval=2 means we use pairs of consecutive characters
        #
        # Example:
        #   "speling" → bigrams: {sp, pe, el, li, in, ng}
        #   "spelling" → bigrams: {sp, pe, el, ll, li, in, ng}
        #   Common: {sp, pe, el, li, in, ng} = 6
        #   All unique: {sp, pe, el, ll, li, in, ng} = 7
        #   Jaccard = 6/7 = 0.857 (very similar!)
        # -------------------------------------------------------
        sim = textdistance.Jaccard(qval=2).normalized_similarity(
            input_word, vocab_word
        )

        # Word probability (how common this word is)
        prob = word_probability(vocab_word, word_freq_dict)

        # Combined score: similarity × probability
        # A good suggestion must be BOTH similar AND common
        score = sim * prob

        similarities.append((
            vocab_word,
            round(sim, 4),
            round(prob, 6),
            round(score, 8)
        ))

    # Sort by final score — highest score = best suggestion
    similarities.sort(key=lambda x: x[3], reverse=True)

    return similarities[:top_n]


# ============================================================
# SECTION 5 — DISPLAY RESULTS NICELY
# ============================================================

def display_results(input_word, results):
    """
    Prints the autocorrect suggestions in a formatted table.

    Columns:
    - Rank           : 1 = best suggestion
    - Suggested Word : the vocabulary word being suggested
    - Similarity     : Jaccard similarity score (0.0 to 1.0)
    - Probability    : how common this word is in the training text
    - Score          : Similarity × Probability (the ranking score)
    """
    print("\n" + "=" * 62)
    print(f"  AUTOCORRECT RESULTS FOR: '{input_word.upper()}'")
    print("=" * 62)
    print(f"  {'Rank':<5} {'Suggested Word':<20} {'Similarity':<12} {'Probability':<14} Score")
    print("-" * 62)

    for rank, (word, sim, prob, score) in enumerate(results, 1):
        medal = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉" if rank == 3 else "  "
        print(f"  {medal} {rank:<3} {word:<20} {sim:<12.4f} {prob:<14.6f} {score:.8f}")

    print("=" * 62)
    print(f"\n  ✨ Best Suggestion: '{results[0][0]}'")
    print("=" * 62)
    print()


# ============================================================
# SECTION 6 — INTERACTIVE KEYBOARD MODE
# ============================================================

def run_interactive_keyboard(vocab, word_freq_dict):
    """
    Runs an interactive loop where you can type any word
    and see autocorrect suggestions instantly.

    Commands:
    - Type any word → get spelling suggestions
    - Type 'quit' or 'exit' → stop the program
    """
    print("\n" + "🎹 " * 25)
    print("   AUTOCORRECT KEYBOARD")
    print("   Powered by KKR GenAI Innovations")
    print("   Website : https://kkrgenaiinnovations.com")
    print("   WhatsApp: +1 470-861-6312")
    print("🎹 " * 25)
    print("\n   Instructions:")
    print("   - Type any word (correctly or incorrectly spelled)")
    print("   - Press Enter to see autocorrect suggestions")
    print("   - Type 'quit' or 'exit' to close the program")
    print()

    while True:
        try:
            user_input = input("  ➤ Type a word: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n  👋 Program stopped. Goodbye!\n")
            break

        # Empty input — prompt again
        if not user_input:
            print("  ⚠️  Please type a word and press Enter!\n")
            continue

        # Exit commands
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("\n  👋 Thanks for using KKR GenAI Autocorrect!")
            print("  Visit us: https://kkrgenaiinnovations.com\n")
            break

        # Run autocorrect
        results = autocorrect(user_input, vocab, word_freq_dict, top_n=5)
        display_results(user_input, results)


# ============================================================
# MAIN — Entry point: this runs when you execute the script
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 62)
    print("  🚀 KKR GenAI Innovations — Autocorrect Keyboard Project")
    print("  📖 Topic: Python + NLP + Machine Learning")
    print("  🌐 https://kkrgenaiinnovations.com")
    print("=" * 62 + "\n")

    # STEP 1: Load vocabulary from text file (or use built-in sample)
    word_freq_dict, vocab = load_vocabulary("sample_text.txt")

    # STEP 2: Run an automated demo with known misspelled words
    print("--- 🎯 Automated Demo: Testing Known Misspellings ---\n")

    demo_tests = [
        "neverteless",   # should find: nevertheless
        "heppiness",     # should find: happiness
        "langauge",      # should find: language
        "algorythm",     # should find: algorithm
        "speling",       # should find: spelling
    ]

    for misspelled_word in demo_tests:
        results = autocorrect(misspelled_word, vocab, word_freq_dict, top_n=3)
        display_results(misspelled_word, results)

    # STEP 3: Enter interactive mode
    print("--- ⌨️  Interactive Mode: Type Your Own Words ---")
    run_interactive_keyboard(vocab, word_freq_dict)
