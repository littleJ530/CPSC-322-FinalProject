import Classifiers.myUtils as myUtils
import random

class DecisionTreeClassifier:
    def __init__(self, F=None, random_state=None):
        self.F = F
        self.random_state = random_state
        self.tree = None

    def fit(self, X, y):
        self.rng = random.Random(self.random_state)
        self.tree = self.tdidt(X, y, list(range(len(X[0]))))
        return self

    def tdidt(self, X, y, available):
        majority = myUtils.majority_label(y)

        if len(set(y)) == 1 or not available:
            return {"type": "leaf", "label": majority}
        
        F = self.F if self.F is not None else len(available)
        attr = myUtils.select_attribute(X, y, available, F, self.rng)
        remaining = [a for a in available if a != attr]

        partitions = {}

        for row, label in zip(X,y):
            value = row[attr]

            if value not in partitions:
                partitions[value] = ([],[])

            partitions[value][0].append(row)
            partitions[value][1].append(label)

        children = {}

        for value in sorted(partitions, key=str):
            px, py = partitions[value]
            children[value] = self.tdidt(px, py, remaining)
            
        return {"type": "attr", "attr": attr, "majority": majority, "children": children}

    def predict_one(self, row):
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