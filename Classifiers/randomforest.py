import math
import random
from collections import Counter

import Classifiers.myUtils as myUtils

__all__ = [
    "compute_entropy",
    "information_gain",
    "select_attribute",
    "sqrt_F",
    "bootstrap_sample",
    "stratified_split",
    "DecisionTreeClassifier",
    "RandomForestClassifier",
]

# ---------------------------------------------------------------------------
# information theory: what a tree uses to choose an attribute
# ---------------------------------------------------------------------------

def compute_entropy(labels):
    n = len(labels)
    if n == 0:
        return 0
    return -sum((c / n) * math.log2(c / n) for c in Counter(labels).values())

def information_gain(X, y, attribute):
    partitions = {}
    for row, label in zip(X, y):
        value = row[attribute]
        if value not in partitions:
            partitions[value] = []
        partitions[value].append(label)

    weighted_entropy = 0
    for labels in partitions.values():
        weight = len(labels) / len(y)
        weighted_entropy += weight * compute_entropy(labels)

    return compute_entropy(y) - weighted_entropy

def select_attribute(X, y, available, F, rng):
    candidates = rng.sample(available, min(F, len(available)))

    best_attribute = candidates[0]
    best_gain = information_gain(X, y, best_attribute)

    for attribute in candidates[1:]:
        gain = information_gain(X, y, attribute)
        if gain > best_gain:
            best_gain = gain
            best_attribute = attribute

    return best_attribute

# ---------------------------------------------------------------------------
# sampling helpers
# ---------------------------------------------------------------------------

def sqrt_F(n_attributes):
    return max(1, round(math.sqrt(n_attributes)))

def bootstrap_sample(X, y, rng):
    n = len(X)
    sampled = [rng.randrange(n) for _ in range(n)]
    drawn = set(sampled)
    out_of_bag = [i for i in range(n) if i not in drawn]
    return ([X[i] for i in sampled], [y[i] for i in sampled],
            [X[i] for i in out_of_bag], [y[i] for i in out_of_bag])

def stratified_split(X, y, test_fraction=1 / 3, random_state=None):
    rng = random.Random(random_state)

    by_label = {}
    for i, label in enumerate(y):
        by_label.setdefault(label, []).append(i)

    test_indexes = []
    for label in sorted(by_label, key=str):
        group = by_label[label][:]
        rng.shuffle(group)
        n_test = int(round(len(group) * test_fraction))
        # never take a whole class into the test set, and take at least one where we can
        n_test = min(max(n_test, 1 if len(group) > 1 else 0), len(group) - 1)
        test_indexes.extend(group[:n_test])

    in_test = set(test_indexes)
    remainder = [i for i in range(len(X)) if i not in in_test]
    test_indexes.sort()

    return ([X[i] for i in remainder], [y[i] for i in remainder],
            [X[i] for i in test_indexes], [y[i] for i in test_indexes])

# ---------------------------------------------------------------------------
# the tree
# ---------------------------------------------------------------------------

class DecisionTreeClassifier:
    def __init__(self, F=None, random_state=None):
        self.F = F
        self.random_state = random_state
        self.tree = None
        self.rng = None

    def fit(self, X, y):
        if not X:
            raise ValueError("cannot fit a decision tree on an empty training set")
        if len(X) != len(y):
            raise ValueError("X and y must be the same length")

        self.rng = random.Random(self.random_state)
        self.tree = self.tdidt(X, y, list(range(len(X[0]))))
        return self

    def tdidt(self, X, y, available):
        majority = myUtils.majority_label(y)

        if len(set(y)) == 1 or not available:
            return {"type": "leaf", "label": majority}

        F = self.F if self.F is not None else len(available)
        attribute = select_attribute(X, y, available, F, self.rng)
        remaining = [a for a in available if a != attribute]

        partitions = {}
        for row, label in zip(X, y):
            value = row[attribute]
            if value not in partitions:
                partitions[value] = ([], [])
            partitions[value][0].append(row)
            partitions[value][1].append(label)

        children = {}
        # sorted by str so the tree is built in a stable order whatever the value types
        for value in sorted(partitions, key=str):
            partition_X, partition_y = partitions[value]
            children[value] = self.tdidt(partition_X, partition_y, remaining)

        return {"type": "attr", "attr": attribute,
                "majority": majority, "children": children}

    def predict_one(self, row):
        if self.tree is None:
            raise ValueError("the tree is not fitted; call fit() first")

        node = self.tree
        while node["type"] == "attr":
            child = node["children"].get(row[node["attr"]])
            if child is None:
                return node["majority"]
            node = child
        return node["label"]

    def predict(self, X):
        return [self.predict_one(row) for row in X]

    def score(self, X, y):
        return myUtils.accuracy(y, self.predict(X))

# ---------------------------------------------------------------------------
# the forest
# ---------------------------------------------------------------------------

class RandomForestClassifier:
    def __init__(self, N=20, M=7, F=None, voting="majority", random_state=None):
        self.N = N
        self.M = M
        self.F = F
        self.voting = voting
        self.random_state = random_state
        self.trees = []
        self.tree_accuracies = []

    def fit(self, X, y):
        if not X:
            raise ValueError("cannot fit a random forest on an empty training set")
        if len(X) != len(y):
            raise ValueError("X and y must be the same length")
        if self.voting not in ("majority", "weighted"):
            raise ValueError('voting must be "majority" or "weighted"')

        rng = random.Random(self.random_state)
        candidates = []

        for i in range(self.N):
            X_train, y_train, X_val, y_val = bootstrap_sample(X, y, rng)
            tree_seed = rng.randrange(2 ** 31)
            tree = DecisionTreeClassifier(F=self.F, random_state=tree_seed)
            tree.fit(X_train, y_train)

            if X_val:
                accuracy = myUtils.accuracy(y_val, tree.predict(X_val))
            else:
                # with a very small dataset every instance can land in the sample,
                # leaving nothing to validate on; keep the tree but rank it last
                accuracy = 0.0
            # i is in the sort key so equal accuracies keep generation order
            candidates.append((accuracy, i, tree))

        candidates.sort(key=lambda candidate: (-candidate[0], candidate[1]))
        kept = candidates[:max(1, self.M)]

        self.trees = [tree for _, _, tree in kept]
        self.tree_accuracies = [accuracy for accuracy, _, _ in kept]
        return self

    def predict_one(self, row):
        if not self.trees:
            raise ValueError("the forest has no trees; call fit() first")

        votes = [tree.predict_one(row) for tree in self.trees]

        if self.voting == "majority":
            return myUtils.majority_label(votes)

        totals = {}
        for label, weight in zip(votes, self.tree_accuracies):
            totals[label] = totals.get(label, 0.0) + weight
        # max() keeps the first label seen on a tie, matching majority voting's rule
        return max(totals, key=lambda label: totals[label])

    def predict(self, X):
        return [self.predict_one(row) for row in X]

    def score(self, X, y):
        return myUtils.accuracy(y, self.predict(X))