import argparse
import os

from matcher.name_matcher import ExactMatch, JaccardSimilarity, LevenshteinDistance, TfidfMatcher, JaroWinkler
from matcher.utils.parse_tsv import TsvIterator
from matcher.utils.split import train_test_split_by_entity
from matcher.eval.eval import evaluate, find_best_threshold

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

LOG_FILE = Path(__file__).resolve().parents[2] / "logs.txt"

def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler()],
    )

SCORERS = {
    "exact": ExactMatch,
    "jaccard": JaccardSimilarity,
    "levenshtein": LevenshteinDistance,
    "tfidf": TfidfMatcher,
    "jarowinkler": JaroWinkler,
}

def parse_args():
    parser = argparse.ArgumentParser(description="Fuzzy name matching")
    parser.add_argument("-f", "--file", default="data/annotated-index.tsv",
                        help="path to the full annotated index tsv")
    parser.add_argument("-s", "--scorer", choices=sorted(SCORERS), default="exact",
                        help="scoring algorithm to use")
    parser.add_argument("-t", "--threshold", type=float, default=0.5,
                        help="score at or above this counts as a match")
    parser.add_argument("--split", choices=["train", "test"], default="test",
                        help="which split to score")
    parser.add_argument("-e", "--evaluate", action="store_true",
                        help="print precision, recall, and F-1")
    parser.add_argument("-p", "--print", dest="print_results", type=int, default=0,
                        metavar="N", help="print the first N (s, t, score, matcher) rows")
    parser.add_argument("--tune", action="store_true",
                    help="pick the best-F-1 threshold on train, then evaluate on test")
    return parser.parse_args()


def main():
    args = parse_args()
    setup_logging()

    # Split once
    base, ext = os.path.splitext(args.file)
    train_path, test_path = f"{base}-train{ext}", f"{base}-test{ext}"

    # Skip the split if the train/test files already have data;
    # delete them to force a re-split.
    already_split = all(
        os.path.exists(p) and os.path.getsize(p) > 0
        for p in (train_path, test_path)
    )
    if not already_split:
        n_train, n_test = train_test_split_by_entity(args.file, train_path, test_path)
        logger.info("Split %s: %d train rows, %d test rows", args.file, n_train, n_test)

    path = train_path if args.split == "train" else test_path
    scorer = SCORERS[args.scorer](None, None, threshold=args.threshold)
    if isinstance(scorer, TfidfMatcher):
        names = set()
        with open(train_path, encoding="utf-8") as fp:
            for line in fp:
                a, b, _ = line.rstrip("\n").split("\t")
                names.update((a, b))
        scorer.fit(sorted(names))
        logger.info("Fit tf-idf vectorizer on %d train names", len(names))
    if args.tune:
        train = list(TsvIterator(train_path, scorer))
        best_t, best_f1 = find_best_threshold(
            [c.label for c in train], [c.score for c in train],
            plot_path=f"plots/{args.scorer}_pr.png", title=f"{args.scorer} (train)")
        logger.info("Best threshold on train: %.4f (F-1 %.4f)", best_t, best_f1)
        scorer.threshold = best_t
    comparisons = list(TsvIterator(path, scorer))

    for c in comparisons[:args.print_results]:
        print((c.name1, c.name2, c.score, args.scorer))

    if args.evaluate:
        results = [(c.label, int(c.score >= scorer.threshold)) for c in comparisons]
        scores = {m: evaluate(results, m) for m in ("precision", "recall", "f1")}
        logger.info("%s on %s (threshold=%.4f): precision=%.4f recall=%.4f f1=%.4f",
                    args.scorer, args.split, scorer.threshold,
                    scores["precision"], scores["recall"], scores["f1"])


if __name__ == "__main__":
    main()
