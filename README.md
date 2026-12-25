# ML from scratch

Реализую алгоритмы машинного обучения с нуля на NumPy. Оцениваю регрессию, классификацию и PCA на тестовых данных. Для сжатия изображения с помощью K-means подбираю палитру по всем пикселям и сравниваю размер файлов и PSNR. В README каждого проекта описаны метод и результат.

## Как запустить

Установите зависимости командой `python3 -m pip install -r requirements.txt`. Откройте папку выбранного проекта и запустите ноутбук в JupyterLab. В каждом README есть инструкция и результаты.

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
