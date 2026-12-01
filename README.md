# matcher: Fuzzy Name Matching

Given two name strings, 'matcher' produces a similarity score from 0 to 1, comparing four scoring methods on a dataset consiting of politician names and aliases.

| Scorer        | `-s` option   | Idea                                                         |
|---------------|---------------|--------------------------------------------------------------|
| Exact match   | `exact`       | 1 if the strings are identical, else 0 (baseline)           |
| Jaccard       | `jaccard`     | Overlap of the two names' character sets                    |
| Levenshtein   | `levenshtein` | Normalized edit-distance similarity (`Levenshtein.ratio`)   |
| Tf-idf cosine | `tfidf`       | Cosine similarity of tf-idf vectors over character 1–4-grams |

## Installation

```bash
conda env create -f environment.yml
conda activate matcher
pip install -e .
```

## Usage

Run from the project root:

```bash
# Exact-match baseline on the test split
matcher -s exact -e

# Pick the best-F-1 threshold on train, plot precision/recall, evaluate on test
matcher -s tfidf --tune -e

# Use a fixed threshold and print the first 5 scored pairs
matcher -s levenshtein -t 0.7 -e -p 5
```

## Results
See discussion.md 