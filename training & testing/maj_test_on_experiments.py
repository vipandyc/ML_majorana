# Read the xgboost model: 94% accuracy
import numpy as np
from sklearn import datasets
import pickle
from matplotlib import pyplot as plt
import xgboost as xgb

with open('clf_xgboost_2d.pickle', 'rb') as f:
    clf2 = pickle.load(f)

# Your measurement data, 28*28 pixel
trial_data = np.load('total_exp_data.npy')
plt.imshow(trial_data[0])

N = len(trial_data)
trial_data = trial_data.reshape((N, -1))
print(np.shape(trial_data))

result_prob = clf2.predict_proba(trial_data)
result = clf2.predict(trial_data)
print(f'Prediction of experiments are (True/False) majorana zero mode:')
print(result)
print('Probabilities:')
print(result_prob)
