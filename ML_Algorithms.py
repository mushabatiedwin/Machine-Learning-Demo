# ==============================
# MACHINE LEARNING FROM SCRATCH
# ==============================

import numpy as np

# ==============================
# 1. LINEAR REGRESSION
# ==============================
class LinearRegressionScratch:
    def __init__(self, lr=0.01, epochs=1000):
        self.lr = lr
        self.epochs = epochs
        self.w = 0
        self.b = 0

    def fit(self, X, y):
        n = len(X)
        for _ in range(self.epochs):
            y_pred = self.w * X + self.b

            dw = (-2/n) * np.sum(X * (y - y_pred))
            db = (-2/n) * np.sum(y - y_pred)

            self.w -= self.lr * dw
            self.b -= self.lr * db

    def predict(self, X):
        return self.w * X + self.b


# ==============================
# 2. LOGISTIC REGRESSION
# ==============================
class LogisticRegressionScratch:
    def __init__(self, lr=0.01, epochs=1000):
        self.lr = lr
        self.epochs = epochs
        self.w = 0
        self.b = 0

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y):
        n = len(X)
        for _ in range(self.epochs):
            z = self.w * X + self.b
            y_pred = self.sigmoid(z)

            dw = (1/n) * np.sum((y_pred - y) * X)
            db = (1/n) * np.sum(y_pred - y)

            self.w -= self.lr * dw
            self.b -= self.lr * db

    def predict(self, X):
        probs = self.sigmoid(self.w * X + self.b)
        return [1 if i > 0.5 else 0 for i in probs]


# ==============================
# 3. K-NEAREST NEIGHBORS (KNN)
# ==============================
class KNNScratch:
    def __init__(self, k=3):
        self.k = k

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y

    def distance(self, x1, x2):
        return np.sqrt(np.sum((x1 - x2) ** 2))

    def predict(self, X):
        predictions = []
        for x in X:
            distances = [self.distance(x, x_train) for x_train in self.X_train]
            k_indices = np.argsort(distances)[:self.k]
            k_labels = [self.y_train[i] for i in k_indices]

            # majority vote
            pred = max(set(k_labels), key=k_labels.count)
            predictions.append(pred)

        return predictions


# ==============================
# 4. DECISION TREE (SIMPLE)
# ==============================
class DecisionTreeScratch:
    def __init__(self, depth=2):
        self.depth = depth

    def fit(self, X, y):
        self.tree = self.build_tree(X, y, self.depth)

    def gini(self, y):
        classes = set(y)
        impurity = 1
        for c in classes:
            p = list(y).count(c) / len(y)
            impurity -= p**2
        return impurity

    def split(self, X, y, feature, threshold):
        left_idx = X[:, feature] < threshold
        right_idx = X[:, feature] >= threshold
        return X[left_idx], X[right_idx], y[left_idx], y[right_idx]

    def best_split(self, X, y):
        best_feature, best_thresh = None, None
        best_gini = float("inf")

        for feature in range(X.shape[1]):
            thresholds = np.unique(X[:, feature])
            for t in thresholds:
                _, _, y_left, y_right = self.split(X, y, feature, t)

                if len(y_left) == 0 or len(y_right) == 0:
                    continue

                gini = (len(y_left)/len(y)) * self.gini(y_left) + \
                       (len(y_right)/len(y)) * self.gini(y_right)

                if gini < best_gini:
                    best_gini = gini
                    best_feature = feature
                    best_thresh = t

        return best_feature, best_thresh

    def build_tree(self, X, y, depth):
        if depth == 0 or len(set(y)) == 1:
            return max(set(y), key=list(y).count)

        feature, thresh = self.best_split(X, y)
        X_l, X_r, y_l, y_r = self.split(X, y, feature, thresh)

        return {
            "feature": feature,
            "threshold": thresh,
            "left": self.build_tree(X_l, y_l, depth-1),
            "right": self.build_tree(X_r, y_r, depth-1)
        }

    def predict_one(self, x, tree):
        if not isinstance(tree, dict):
            return tree

        if x[tree["feature"]] < tree["threshold"]:
            return self.predict_one(x, tree["left"])
        else:
            return self.predict_one(x, tree["right"])

    def predict(self, X):
        return [self.predict_one(x, self.tree) for x in X]


# ==============================
# TESTING ALL MODELS
# ==============================
if __name__ == "__main__":

    # Linear Regression Test
    X = np.array([1,2,3,4,5])
    y = np.array([2,4,5,4,5])

    lr = LinearRegressionScratch()
    lr.fit(X, y)
    print("Linear Regression:", lr.predict(np.array([6])))

    # Logistic Regression Test
    X_log = np.array([1,2,3,4,5])
    y_log = np.array([0,0,0,1,1])

    logr = LogisticRegressionScratch()
    logr.fit(X_log, y_log)
    print("Logistic Regression:", logr.predict(np.array([1,2,3,4,5])))

    # KNN Test
    X_knn = np.array([[1,2],[2,3],[3,3],[6,5],[7,7]])
    y_knn = np.array([0,0,0,1,1])

    knn = KNNScratch(k=3)
    knn.fit(X_knn, y_knn)
    print("KNN:", knn.predict(np.array([[5,5]])))

    # Decision Tree Test
    X_tree = np.array([[2,3],[1,5],[3,6],[6,2],[7,3]])
    y_tree = np.array([0,0,0,1,1])

    dt = DecisionTreeScratch(depth=2)
    dt.fit(X_tree, y_tree)
    print("Decision Tree:", dt.predict(X_tree))