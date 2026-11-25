# Решение команды Custom Teacher–Student

`model_custom.joblib` — присланная модель. `predict.py` использует её по умолчанию. Витрина находится в `deals/v7_team_custom__77_numeric/features.parquet`. Метаданные читаются из `deals/v1_cleaned_csv/`.

Проверка на наших десяти разбиениях воспроизводится в `23.90__10splits__v7_team_custom_teacher_colab.ipynb`. Лучший результат проверенного варианта — 23,90. Прогнозы и метрики проверки находятся в `ML/results/v7_team_custom_teacher/`, исходные выгрузки из пакета — в её подпапке `package_predictions/`.

`train_custom_model.py` и `run_stability_test.py` сохранены как присланный код с обновлёнными путями данных. Для сравнения по общим фолдам используйте ноутбук.
