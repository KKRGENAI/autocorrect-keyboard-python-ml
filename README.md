# Autocorrect Keyboard with Python and Machine Learning

> **By [KKR GenAI Innovations](https://kkrgenaiinnovations.com)** — Expert AI & ML Training for Everyone

---

## What Is This Project?

This project builds a fully working **autocorrect keyboard** using Python. It uses concepts from:
- **Natural Language Processing (NLP)** — processing and understanding text
- **Probabilistic Machine Learning** — using word frequencies as probabilities
- **String Similarity (Jaccard Distance)** — measuring how similar two words are

When you type a misspelled word like `"neverteless"`, the system suggests the correct word `"nevertheless"`.

---

## How It Works (Quick Summary)

```
User types "neverteless"
       ↓
System checks vocabulary → not found (misspelled!)
       ↓
For each word in vocabulary, calculate:
   Jaccard Similarity × Word Probability = Final Score
       ↓
Sort by score → top result = "nevertheless"
       ↓
Output: ✨ Best Suggestion: 'nevertheless'
```

---

## Quick Start

### 1. Install the required library

```bash
pip install -r requirements.txt
```

### 2. Run the program

```bash
python autocorrect.py
```

That's it! The program:
- Loads vocabulary from `sample_text.txt`
- Runs an automated demo with known misspellings
- Enters interactive mode where you can type any word

---

## Project Structure

```
autocorrect-keyboard-python-ml/
├── autocorrect.py      ← Main Python program
├── sample_text.txt     ← Vocabulary source text
├── requirements.txt    ← Dependencies (textdistance)
├── index.html          ← Full tutorial web page
├── assets/
│   └── style.css       ← Tutorial page styling
└── README.md           ← This file
```

---

## Example Output

```
============================================================
  AUTOCORRECT RESULTS FOR: 'NEVERTELESS'
============================================================
  Rank  Suggested Word       Similarity   Probability    Score
------------------------------------------------------------
  🥇 1   nevertheless         0.8182       0.000588       0.00048132
  🥈 2   never                0.5714       0.000294       0.00016800
  🥉 3   eternal              0.4545       0.000120       0.00005454
============================================================

  ✨ Best Suggestion: 'nevertheless'
============================================================
```

---

## Libraries Used

| Library | Purpose | Install |
|---------|---------|---------|
| `textdistance` | Jaccard similarity calculation | `pip install textdistance` |
| `re` | Text cleaning (regex) | Built into Python |
| `collections.Counter` | Word frequency counting | Built into Python |

---

## Improve the Results

For better autocorrect, download a free book from [Project Gutenberg](https://www.gutenberg.org/) and save it as `sample_text.txt`. More vocabulary = smarter corrections!

---

## Connect With KKR GenAI Innovations

| Platform | Link |
|----------|------|
| 🌍 Website | [kkrgenaiinnovations.com](https://kkrgenaiinnovations.com) |
| 𝕏 Twitter/X | [@kkr_genai_](https://x.com/kkr_genai_) |
| 📘 Facebook | [kkrgenaiinnovations](https://www.facebook.com/kkrgenaiinnovations) |
| 📸 Instagram | [@kkrgenaiinnovations](https://www.instagram.com/kkrgenaiinnovations/) |
| 💼 LinkedIn | [KKR GenAI Innovations](https://www.linkedin.com/company/kkr-genai-innovations/about/) |
| 💬 WhatsApp | [+1 470-861-6312](https://wa.me/14708616312) |
| 📧 Email | info@kkrgenaiinnovations.com |

---

© 2025 KKR GenAI Innovations. All Rights Reserved.
