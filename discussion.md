# Discussion

## Results
My hardware was able to handle it so I scored the full data.

Scores are on the test split (last 50 of 250 unique query names, 500,000 rows).
Thresholds were chosen on the train split by maximizing F-1.

| Method             | Threshold | Precision | Recall | F-1    |
|--------------------|-----------|-----------|--------|--------|
| Exact Match        | n/a       | 1.0000    | 0.1000 | 0.1818 |
| Jaro-Winkler       | 0.8833    | 0.3868    | 0.2562 | 0.3083 |
| Jaccard Similarity | 0.7619    | 0.5556    | 0.3125 | 0.4000 |
| Levenshtein        | 0.6977    | 0.4101    | 0.3563 | 0.3813 |
| Cosine Similarity  | 0.4679    | 0.5135    | 0.5938 | 0.5507 |

## Discussion Questions

**What would we expect to happen if we changed the threshold? For instance, what does a threshold of 1.0 mean intuitively? What about a threshold of 0.01? Reference precision and recall**


If the threshold were changed, this would affect the rate in which the model flags a positive match. For example, if the threshold were 1.0, this would be the same as exact match. The precision would be high, but the recall would be low. Conversely, a threshold of 0.01 would require little evidence for a positive flag. This would result in high precision, but very low recall. 

**What is the optimal threshold for the Jaccard similarity?**


![Jaccard precision and recall vs. threshold](plots/jaccard_pr.png)

The optimal threshold for the Jaccard similarity is 0.7619. This is the theshold where the highest F-1 score is achieved at 0.4. Precision and recall at this threshold are 0.5556 and 0.3125 respectively. s

**Levenshtein threshold**


The optimal threshold for Levenshtein distance is 0.6977.

![Levenshtein presicion and recall vs. threshold](plots/levenshtein_pr.png)

**Why use character n-grams instead of full names as tokens**


If each name were a single token, then tf-idf with cosine similarity would be very similar to exact match. Since this is fuzzy matching, we want realted or misspelled forms to end up close together. Full name tokens would not accomplish this as well as character n-grams. Additionaly, n-grams keep some order so they are a good compromise between full name token and unigram for this method.

![TF-IDF presicion and recall vs. threshold](plots/tfidf_pr.png)

**English vs. Chinese names**


The only takeaway that I had is that the Hanzi names did have some sort of delimeter for what I am assuming is different parts of the the name. In the serach results, it appeard as a "*" or something similar. If the goal were to accept both English and Chinese characters as a query for a list of English and Chinese aliases, machine translation would have to be added as an intermediary step. I would assume that for the efficiency of the system, the query would be translated and the English version of the query would return the Enlgish matches and the translated Chinese version of the query would return the Chinese matches. 

**Jaro-Winkler**


The Jaro-Winkler method was created by two researchers of the same name in an attempt to link matching records, like names and addresses, across cencus databases. It expands on the base Jaro score, which scores strings based on shared characters in a set distance, by adding a boost in score when both strings share a common prefix. Although this is an older method, I picked it because it is directly linked to the theme of the project.Ultimately, it scored the worst out of all the method except for exact match, but shows a good progression in string comparison methods. 

![Jaro-Winkler presicion and recall vs. threshold](plots/jarowinkler_pr.png)

