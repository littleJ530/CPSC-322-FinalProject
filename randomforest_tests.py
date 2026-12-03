"""Tests for random forest classifier"""

import math
import pytest

import Classifiers.randomforest as rf
# uncomment once randomforest is implemented

# in order; code, industry, emission factor w/ margins, margin
SAMPLE = [
    ("111110", "Soybean Farming", 1.326, 0.103),
    ("111140", "Wheat Farming", 3.007, 0.134),
    ("111211", "Potato Farming", 0.588, 0.077),
    ("111310", "Orange Groves", 0.500, 0.081),
    ("211120", "Crude Petroleum Extraction", 0.830, 0.058),
    ("212111", "Bituminous Coal Surface Mining", 2.016, 0.270),
    ("327310", "Cement Manufacturing", 3.858, 0.090),
    ("324110", "Petroleum Refineries", 0.859, 0.071),
    ("562212", "Solid Waste Landfill", 10.989, 0.000),
    ("541110", "Offices of Lawyers", 0.054, 0.000),
    ("541511", "Custom Computer Programming", 0.097, 0.000),
    ("522110", "Commercial Banking", 0.048, 0.000),
    ("445110", "Supermarkets", 0.238, 0.000),
    ("722511", "Full-Service Restaurants", 0.218, 0.000),
    ("334111", "Electronic Computer Manufacturing", 0.112, 0.072),
    ("336111", "Automobile Manufacturing", 0.279, 0.066),
]

def features_of(code, margin):
    """returns first 2 digits of the naics code, as well as if there are margins"""
    return [code[:2], "some" if margin >0 else "none"]

def entropy(p_bad, p_acceptable, p_good):
    """computes and returns entropy"""
    return -sum(p * math.log2(p) for p in (p_bad, p_acceptable, p_good) if p > 0)

X = [features_of(code, m) for code, _, _, m in SAMPLE]
y = ["bad" if ef >= 0.387 
     else "acceptable" if ef > 0.185 and ef < 0.387 
     else "good" for _, _, ef, _ in SAMPLE]

def test_fixture_works():
    """tests that the manually input data is classified how we think it is"""
    assert len(X) == 16
    assert y.count("bad") == 9
    assert y.count("acceptable") == 3
    assert y.count("good") == 4
    assert X[0] == ["11", "some"]
    assert X[13] == ["72", "none"]

def test_entropy_of_labels():
    expected = entropy(9/16, 3/16, 4/16)
    assert rf.compute_entropy(y) == pytest.approx(expected)



