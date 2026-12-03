import Classifiers.myUtils as myUtils
import math
import random
from collections import Counter

def compute_entropy(labels):
    n = len(labels)
    if n == 0:
        return 0
    return -sum((c/n) * math.log2(c/n) for c in Counter(labels).values())


class DecisionTreeClassifier:
    # def __init__():
    # def fit():
    # def predict(): 

class RandomForestClassifier:
   # def __init__():
   # def fit():
   # def predict():