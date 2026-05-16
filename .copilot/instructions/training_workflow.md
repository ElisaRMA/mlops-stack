# Como usar experiment_config.yml + training.py

## Fluxo básico

O `experiment_config.yml` é o painel de controle. O `training.py` lê esse arquivo e faz tudo automaticamente.

### Para treinar do zero ou experimentar:
1. Edite `experiment_config.yml`:
   - Defina `model_to_deploy: False`
   - Escolha o algoritmo e hiperparâmetros
   - Ajuste seed, test_size, etc.
2. Rode `training.py` no Databricks
3. Veja as métricas na run do MLflow

### Para retreinar com novos parâmetros:
1. Edite `experiment_config.yml`:
   - Mude `hyperparameters` (ex: `n_estimators: 500`)
   - Ou mude o `algorithm` (ex: `GradientBoostingClassifier`)
2. Rode `training.py` — uma nova run será criada automaticamente com versão incrementada

### Para fazer deploy do modelo:
1. Edite `experiment_config.yml`:
   - Defina `model_to_deploy: True`
2. Rode `training.py`
3. O modelo será treinado no dataset COMPLETO (treino+teste) e registrado no Unity Catalog com alias "dev"

## Exemplos de config

### Random Forest
```yaml
model:
  algorithm: "RandomForestClassifier"
  module: "sklearn.ensemble"
  hyperparameters:
    n_estimators: 300
    class_weight: "balanced"
    random_state: 42
    n_jobs: -1
```

### Gradient Boosting
```yaml
model:
  algorithm: "GradientBoostingClassifier"
  module: "sklearn.ensemble"
  hyperparameters:
    n_estimators: 200
    learning_rate: 0.1
    max_depth: 5
    random_state: 42
```

### Logistic Regression
```yaml
model:
  algorithm: "LogisticRegression"
  module: "sklearn.linear_model"
  hyperparameters:
    C: 1.0
    max_iter: 1000
    random_state: 42
```

## Regras
- O `requirements.txt` deve ter TODAS as libs pinadas com `==`
- O `run_name` no config define o prefixo das runs — versão é adicionada automaticamente
- Se `model_to_deploy: False`, nada é registrado no UC — é só experimentação
