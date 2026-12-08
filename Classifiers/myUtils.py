import math
import Classifiers.mypytables as mypytable

def get_frequency(values):
    frequencies = []

    for value in values:
        found = False

        for pair in frequencies:
            if pair[0] == value:
                pair[1] += 1
                found = True
                break

        if not found:
            frequencies.append([value, 1])

    frequencies.sort(key=lambda pair: pair[1], reverse=True)

    return frequencies

def compute_euclidean_distance(v1, v2):
    distance = 0

    for i in range(len(v1)):
        distance += (v1[i] - v2[i]) ** 2

    return math.sqrt(distance)

def my_discretizer(value):
    if value >= 100:
        return "high"
    else:
        return "low"

def check_duplicate(inFile, outFile, dupChecks):
    file = mypytable.MyPyTable()
    file.load_from_file(inFile)

    print("Files original instance: ", len(file.data))

    file_duplicates = file.find_duplicates(dupChecks)  

    print("File Duplicates")
    for item in file_duplicates:
        print(item)

    file.remove_rows(file_duplicates)
    file.save_to_file(outFile)

def outerJoin(file1, file2, filters):
    mpg = mypytable.MyPyTable()
    mpg.load_from_file(file1)

    prices = mypytable.MyPyTable()
    prices.load_from_file(file2)

    joined = mpg.perform_full_outer_join(prices, filters)
    return joined

def joinSave(inFile1, inFile2, outFile, filters):
    file1 = mypytable.MyPyTable()
    file1.load_from_file(inFile1)

    file2 = mypytable.MyPyTable()
    file2.load_from_file(inFile2)

    joined = file1.perform_full_outer_join(file2, filters)
    joined.save_to_file(outFile)

    print("Joined dataset instances: ", len(joined.data))
    joined.pretty_print()

def summarizeStats(file, names):
    data = mypytable.MyPyTable()
    data.load_from_file(file)
    summary = data.compute_summary_statistics(names)
    print("Summarized Stats:")
    summary.pretty_print()

def removeMissingValues(inFile, outFile, names):
    file = mypytable.MyPyTable()
    file.load_from_file(inFile)

    rowsToRemove = []

    for i, row in enumerate(file.data):
        if "NA" in row:
            rowsToRemove.append(i)

    file.drop_rows(rowsToRemove)
    file.save_to_file(outFile)

    print("Instances Left After Removal: ", len(file.data))
    print("Summarized Information")
    summary = file.compute_summary_statistics(names)
    summary.pretty_print()

def averageMissingValues(inFile, outFile, columns):
    file = mypytable.MyPyTable()
    file.load_from_file(inFile)
    
    for column in columns:
        index = file.column_names.index(column)

        values = []
        for row in file.data:
            if row[index] != "NA":
                values.append(float(row[index]))
        if values:
            average = sum(values) / len(values)
            for row in file.data:
                if row[index] == "NA":
                    row[index] = average
    file.save_to_file(outFile)
    print("Summarized Information")
    summary = file.compute_summary_statistics(columns)
    summary.pretty_print()

def clear(filename):
    with open(filename, "w") as file:
        pass


def majority_label(values):
    frequency = get_frequency(values)
    return frequency[0][0]

def entropy(values):
    frequencies = get_frequency(values)
    total = len(values)

    result = 0

    for value, count in frequencies:
        probability = count/total
        result -= probability * math.log2(probability)

    return result

def information_gain(X, y, attribute):
    total_entropy = entropy(y)
    partitions = {}
    for row, label in zip(X,y):
        value = row[attribute]
        if value not in partitions:
            partitions[value] = []
        partitions[value].append(label)
    weighted_entropy = 0
    for labels in partitions.values():
        weight = len(labels)/len(y)
        weighted_entropy += weight * entropy(labels)
    return total_entropy - weighted_entropy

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

def accuracy(actual, predicted):
    correct = 0
    for a, p in zip(actual, predicted):
        if a==p:
            correct +=1
    return correct / len(actual)