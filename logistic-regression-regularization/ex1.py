import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, log_loss
from matplotlib import pyplot as plt


from functions import computeCost, gradientDescent, plotData, sigmoid, plotDecisionBoundary, predict, polynomial_features

data = np.loadtxt('ex2data2.txt', delimiter=',')

X = data[:, :2]
y = data[:, 2].astype(int)
X, X_test, y, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)
plotData(X, y)
mean = X.mean(axis=0)
std = X.std(axis=0)
X = (X - mean) / std
plotData(X, y)


X_new = polynomial_features(X)
X_test_features = polynomial_features((X_test - mean) / std)

regularizations = ['l1', 'l2', 'elastic']
lambdas_regularized = [0.001, 1, 5, 50, 100]
fig, axes = plt.subplots(
    len(regularizations), len(lambdas_regularized),
    figsize=(20, 12), sharex=True, sharey=True,
    constrained_layout=True
)
fig.suptitle('Сравнение регуляризаций')


for regularization in ['без регуляризации', 'l1', 'l2', 'elastic']:
    if regularization == 'без регуляризации':
        lambdas = [0]
    else:
        lambdas = lambdas_regularized

    for col, lambda_ in enumerate(lambdas):
        theta = np.zeros(X_new.shape[1])

        for i in range(100000):
            theta = gradientDescent(
                X_new, y, theta, 0.05,
                lambda_=lambda_,
                regularization=regularization
            )

        if regularization == 'l2' and lambda_ == 1:
            theta_best = theta.copy()

        probabilities = sigmoid(X_new @ theta)
        classes = (probabilities >= 0.5).astype(int)

        accuracy = np.mean(classes == y)
        logloss = computeCost(X_new, y, theta, regularization='none')

        print(regularization, lambda_, 'train accuracy:', accuracy, 'train logloss:', logloss)

        if regularization == 'без регуляризации':
            plt.figure(figsize=(7, 6))
        else:
            row = regularizations.index(regularization)
            plt.sca(axes[row, col])

        plt.title(f'{regularization}, λ={lambda_}\nAccuracy: {accuracy:.1%}')
        plotDecisionBoundary(X_new, y, theta)



test_probabilities = sigmoid(X_test_features @ theta_best)
print('L2, λ=1, test accuracy:', accuracy_score(y_test, test_probabilities >= 0.5))
print('L2, λ=1, test logloss:', log_loss(y_test, test_probabilities))

chip = np.array([[0.72523, 0.44371]])
probabilities, classes = predict(chip, theta_best, mean, std)

print('Вероятность неисправности:', probabilities[0])
print('Результат:', 'неисправен' if classes[0] == 1 else 'исправен')


plt.show()
