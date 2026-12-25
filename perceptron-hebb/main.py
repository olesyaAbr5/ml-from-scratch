import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
import matplotlib.pyplot as plt
import pandas as pd

from functions import train, plotData, plotDecisionBoundary

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)
pd.set_option('display.max_rows', None)

data = np.loadtxt('data.csv', delimiter=',', skiprows=1)
data, test = train_test_split(data, test_size=0.2, random_state=42, stratify=data[:, 2])
X = data[:, :2]
Y = data[:, 2]
X = np.column_stack([np.ones(X.shape[0]), X])

plotData(data)
plt.title('Точки двух множеств')
plt.show()

np.random.seed(1)
w = np.random.uniform(-1, 1, size=3)
print('Начальные веса:', w)

w, table = train(X, Y, w)
print(table)
print('Эпох:', table['epoch'].max())
print('Итоговые веса:', w)

plotDecisionBoundary(w, data)
plt.show()

pred = (test[:, :2] @ w[1:] + w[0] > 0).astype(int)
print('Accuracy на тесте:', accuracy_score(test[:, 2], pred))
print('F1 на тесте:', f1_score(test[:, 2], pred))
