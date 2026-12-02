import Classifiers.myUtils as myUtils

class MyKNeighborsClassifier:
    def __init__(self, n_neighbors=3):
        self.n_neighbors = n_neighbors
        self.X_train = None
        self.y_train = None

    def fit(self, X_train, y_train):
        self.X_train = X_train
        self.y_train = y_train

    def kneighbors(self, X_test):
        distances = []
        neighbor_indices = []

        for test_instance in X_test:
            instance_distances = []

            for i, train_instance in enumerate(self.X_train):
                distance = myUtils.compute_euclidean_distance(test_instance, train_instance)
                instance_distances.append((distance, i))

            instance_distances.sort()

            nearest = instance_distances[:self.n_neighbors]

            distances.append([neighbor[0] for neighbor in nearest])
            neighbor_indices.append([neighbor[1] for neighbor in nearest])

        return distances, neighbor_indices

    def predict(self, X_test):
        distances, neighbor_indices = self.kneighbors(X_test)
        y_predict = []

        for neighbors in neighbor_indices:
            neighbor_labels = []

            for index in neighbors: 
                neighbor_labels.append(self.y_train[index])

            prediction = myUtils.get_frequency(neighbor_labels)
            y_predict.append(prediction[0][0])
        
        return y_predict