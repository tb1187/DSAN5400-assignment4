import abc
import csv
import collections.abc
import dataclasses

from matcher.name_matcher import NameMatchScorer

import logging

logger = logging.getLogger(__name__)
LOG_EVERY = 500_000


@dataclasses.dataclass
class Comparison:
    """Class representing two names and their similarity"""
    name1: str
    name2: str
    score: float = 0.0
    label: int = 0  # gold label from the tsv: 1 = match, 0 = no match


class DocIterator(abc.ABC, collections.abc.Iterator):
    def __str__(self):
        return self.__class__.__name__


class TsvIterator(DocIterator):
    """Iterator to iterate over tsv-formatted documents."""
    def __init__(self, path, scorer=None): # scorer needed to be added as an argument 
        if scorer is not None and not isinstance(scorer, NameMatchScorer):
            raise TypeError(
                f"scorer must be a NameMatchScorer instance, got {type(scorer).__name__}"
            )
        self.path = path
        self.scorer = scorer
        self.fp = open(self.path, encoding='utf-8')
        self.reader = csv.reader(self.fp, delimiter='\t')
        # we don't want to skip the first row because it isn't a header
        self.count = 0
        logger.info("Started scoring %s with %s", path, type(scorer).__name__)

    def __iter__(self):
        return self

    def __next__(self):
        try:
            row = next(self.reader)
        except StopIteration:
            self.fp.close()
            logger.info("Finished scoring %s: %d pairs", self.path, self.count)
            raise
        self.count += 1
        if self.count % LOG_EVERY == 0:
            logger.info("Scored %d pairs", self.count)
        name1, name2 = row[0], row[1]
        label = int(row[2]) if len(row) > 2 else 0
        score = self.scorer.score(name1, name2) if self.scorer is not None else 0.0
        return Comparison(name1, name2, score, label)
