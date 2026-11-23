# Decision Tree

A decision tree predicts a label by asking a sequence of yes/no questions about the features. Each question is a split, such as "is worst radius <= 16.8?". Leaves hold the final prediction.

## How it splits

Each split is chosen to make the child nodes as pure as possible, measured by Gini impurity:

Gini = 1 − Σ pᵢ²

Worked example: a node with 6 positive and 4 negative samples has Gini 0.48. Split A produces a pure left child and a mixed right child, with a weighted Gini of 0.267, so its gain is 0.48 − 0.267 = **0.213**. Split B produces a gain of only **0.03**, so the tree picks Split A.

## Implementation

The from-scratch version is in `decision_tree_scratch.ipynb`. It includes:
- `gini` and `split_gain`, tested against hand calculations
- `best_split`, which searches every feature and threshold
- `build_tree` and `predict`, which grow and walk the tree recursively

On the Breast Cancer Wisconsin dataset (455 training, 114 test samples, stratified split), the from-scratch tree at depth 3 scores **0.9386** test accuracy, the same as sklearn's `DecisionTreeClassifier` with the same depth.

## Results

**Depth vs. accuracy**

| Depth | Train | Test |
|---|---|---|
| 1 | 0.9231 | 0.9211 |
| 2 | 0.9582 | 0.9035 |
| 3 | 0.9758 | **0.9386** |
| 4 | 0.9868 | **0.9386** |
| 5 | 0.9934 | 0.9298 |
| 7 | 1.0000 | 0.9298 |
| 10 | 1.0000 | 0.9298 |

Train accuracy reaches 1.0 at depth 7, while test accuracy stops improving after depth 3. That gap is overfitting.

**Pruning (cost-complexity, `ccp_alpha`)**

| alpha | Leaves | Train | Test |
|---|---|---|---|
| 0.00000 | 19 | 1.0000 | 0.9123 |
| 0.00287 | 12 | 0.9912 | 0.9386 |
| 0.00764 | 5 | 0.9714 | 0.9386 |
| 0.01439 | 4 | 0.9582 | 0.8947 |
| 0.05433 | 2 | 0.9231 | 0.9211 |

I chose alpha **0.00764**: it matches the best test accuracy with 5 leaves instead of 19. The test differences between alphas are small. With 114 test samples, one prediction moves accuracy by about 0.9%, so this choice is a judgment call. A better method would tune alpha with 5-fold cross-validation on the training set and use the test set once.

**Comparison with Logistic Regression** (same split, features standardized)

| Model | Accuracy | Precision | Recall | ROC-AUC |
|---|---|---|---|---|
| Pruned tree | 0.9386 | 0.9452 | 0.9583 | 0.9446 |
| Logistic Regression | 0.9825 | 0.9861 | 0.9861 | 0.9954 |

Logistic Regression wins on every metric. This dataset's classes are close to linearly separable, and a linear boundary fits them well. A tree approximates that boundary with axis-aligned cuts, which costs accuracy here.

## When to use a decision tree

- **Use it** when you need rules someone can read and check, or when features mix numbers and categories with little preprocessing.
- **Avoid it** when you need the highest accuracy on data with a roughly linear boundary, or when small data changes would produce a very different tree.

## Interview questions

1. Why does a shallow tree generalize better than a deep one?
A shallow tree can only ask a few questions, so it learns the broad patterns that hold across many patients. A deep tree keeps asking questions until it isolates individual training examples, which means it learns quirks that won’t appear in new data. At depth 3 this dataset gives the best test accuracy, while at depth 10 the tree memorizes the training set (1.0000) and loses ground on test data.

2. What is the difference between Gini impurity and entropy?
Both measure how mixed a group is, and both are 0 for a pure group. Gini is 1 minus the sum of squared class proportions, and entropy is the negative sum of each proportion times its log. They usually pick the same splits. Gini is slightly cheaper to compute because it has no logarithm, which is why sklearn uses it by default.

3. Why is a single decision tree unstable, and what methods address that?
A small change in the data can change the root split, and every split below it changes too, so the whole tree can look different. Ensemble methods fix this by combining many trees. Random Forests train trees on random samples and random feature subsets, then average their votes. Gradient boosting builds trees one after another, each correcting the errors of the last.