# ML from scratch

Реализую алгоритмы машинного обучения с нуля на NumPy. Решаю задачи регрессии, классификации и сжатия изображений. В README каждого проекта рассказываю, как работает алгоритм, как я оцениваю качество и какие результаты получаю.

## Как запустить

В корне репозитория установите зависимости для Python 3.10 или новее и запустите JupyterLab.

```bash
python3 -m pip install -r requirements.txt
python3 -m jupyter lab
```

Откройте ноутбук выбранного проекта и выберите **Run → Run All Cells**.

## Регрессия и классификация

- [Прогноз прибыли автосервиса](linear-regression/README.md)
- [Множественная линейная регрессия](linear-regression-multi/README.md)
- [Персептрон для классификации точек](perceptron-hebb/README.md)
- [Диагностика двигателя по двум признакам](logistic-regression/README.md)
- [Регуляризация в классификации микрочипов](logistic-regression-regularization/README.md)

## Распознавание рукописных цифр

- [Распознавание цифр методом One-vs-Rest](digits-one-vs-rest/README.md)
- [Многоклассовая логистическая регрессия для цифр](digits-softmax/README.md)
- [Распознавание цифр сетью с одним скрытым слоем](digits-hidden-layer/README.md)
- [Сравнение tanh и ReLU для распознавания цифр](digits-deep-network/README.md)
- [Влияние dropout на распознавание цифр](digits-dropout/README.md)

## Сжатие изображений

- [Сжатие изображения с помощью K-means](image-palette/README.md)
- [Сжатие изображений лиц методом PCA](faces-pca/README.md)
