import numpy as np
from matplotlib import pyplot as plt
from scipy.ndimage import gaussian_filter
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import xgboost as xgb
import pickle


# load your generated data
good_data_small = np.load('datasets/True_majsts_data_small.npy')
good_data_large = np.load('datasets/True_majsts_data_large.npy')
bad_data_small = np.load('datasets/Andreev_majsts_data_small.npy')
bad_data_large = np.load('datasets/Andreev_majsts_data_large.npy')
ugly_data_small = np.load('datasets/Ugly_majsts_data_small.npy')
ugly_data_large = np.load('datasets/Ugly_majsts_data_large.npy')

good_data = np.concatenate([good_data_small, good_data_large], axis=0)
bad_data = np.concatenate([bad_data_small, bad_data_large], axis=0)
ugly_data = np.concatenate([ugly_data_small, ugly_data_large], axis=0)

N1, N2, N3 = len(good_data), len(bad_data), len(ugly_data)
data = np.concatenate([good_data, bad_data, ugly_data], axis=0)

N = len(data)
# we can keep the order, because scikit can shuffle them later
labels = np.concatenate([np.ones(N1), np.zeros(N2), np.zeros(N3)])

# add noise and smearing
for i in range(N):
    data[i] += 0.2 * np.random.normal(size=(28, 28))
    data[i] = gaussian_filter(data[i], sigma=1)
data = data.reshape((N, -1))

# PCA
pca = PCA(n_components=2)
data_pca = pca.fit_transform(data)
colors = ['#4DBBD5FF' if label == 0 else '#E64B35FF' for label in labels]
plt.scatter(data_pca[:, 0], data_pca[:, 1], c=colors, s=0.5)
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.title('2D Data')
plt.xticks([])
plt.yticks([])
#plt.colorbar(label='Label')
plt.savefig('2dbefore_anomaly.png')
plt.show()

# Anomaly detection
clf = IsolationForest(n_estimators=50, max_samples='auto', contamination=0.1, random_state=42)
clf.fit(data)

# filter
predictions = clf.predict(data)
data = data[predictions == 1]
data_pca = pca.fit_transform(data)
labels = labels[predictions == 1]

colors = ['#4DBBD5FF' if label == 0 else '#E64B35FF' for label in labels]
plt.scatter(data_pca[:, 0], data_pca[:, 1], s=0.5, c=colors)
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.title('2D Data')
plt.xticks([])
plt.yticks([])
#plt.colorbar(label='Label')
plt.savefig('2dafter_anomaly.png')
plt.show()

# SVM training
pca = PCA(n_components=2)
data_pca = pca.fit_transform(data)
X_train, X_test, y_train, y_test = train_test_split(data_pca, labels.ravel(), test_size=0.25, random_state=42)

# Create a SVC with a linear kernel
svm = SVC(kernel='linear')

# Train the model
svm.fit(X_train, y_train)

# Predict on the test data
y_pred = svm.predict(X_test)

# Generate the confusion matrix
cm = confusion_matrix(y_test, y_pred, normalize='true')

# Display the confusion matrix
disp = ConfusionMatrixDisplay(cm, display_labels=['Topo.', 'Trivial']).plot(cmap='coolwarm')

# Change text colors
for text in disp.text_:
    for subtext in text:
        subtext.set_color('white')

plt.savefig('2dlinear_confusion.svg')

# Check the accuracy
accuracy = accuracy_score(y_test, y_pred)
print('Accuracy:', accuracy)

# Create a random forest classifier
clf = RandomForestClassifier(n_estimators=50, random_state=42)

X_train, X_test, y_train, y_test = train_test_split(data, labels.ravel(), test_size=0.25, random_state=42)
# Train the model on the PCA-transformed data
clf.fit(X_train, y_train)

# Predict on the test data
y_pred = clf.predict(X_test)
# Check the accuracy
accuracy = accuracy_score(y_test, y_pred)
print('Accuracy:', accuracy)


# Now for XGBoost
# Splitting the data
X_train, X_test, y_train, y_test = train_test_split(data, labels.ravel(), test_size=0.25, random_state=42)

# Create DMatrix for train data
dmatrix_train = xgb.DMatrix(data=X_train, label=y_train)
dmatrix_test = xgb.DMatrix(data=X_test, label=y_test)

# Set the parameters
params = {
    'objective': 'binary:logistic'}
'''
    'max_depth': 6,
    'eta': 0.1,
    "subsample": 1,
    "gamma": 5,
    "lambda": 0,
    "alpha": 0.3
}
'''
# Train the final model
bst = xgb.train(params, dmatrix_train, num_boost_round=200)

# Make predictions on test data
y_pred = bst.predict(dmatrix_test)
y_pred = np.array([1 if p > 0.5 else 0 for p in y_pred])


# Generate the confusion matrix
cm = confusion_matrix(y_test, y_pred, normalize='true')

# Display the confusion matrix
disp = ConfusionMatrixDisplay(cm, display_labels=['Topo.', 'Trivial']).plot(cmap='coolwarm')

# Change text colors
for text in disp.text_:
    for subtext in text:
        subtext.set_color('white')

#plt.savefig('1dboost_confusion.svg')
# Check the accuracy
accuracy = accuracy_score(y_test, y_pred)
print('Accuracy:', accuracy)

# save the model
with open('clf_xgboost_2d.pickle', 'wb') as f:
    pickle.dump(bst, f)