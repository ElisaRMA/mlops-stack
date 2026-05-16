# Databricks notebook source
# MAGIC %md
# MAGIC # Treinamento e Registro de Modelo
# MAGIC
# MAGIC Este notebook lê o `experiment_config.yml` e treina o modelo definido lá.
# MAGIC Para retreinar com novos parâmetros, altere o YAML e rode novamente.

# COMMAND ----------

# MAGIC %pip install -r ./requirements.txt -qq
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

import os
import importlib
import yaml
import mlflow
import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from mlflow.models import infer_signature
from sys import version_info
import re

# Fix path no Databricks
notebook_dir = "/Workspace" + os.path.dirname(
    dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
)
os.chdir(notebook_dir)

mlflow.autolog(disable=True)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Carregar Configuração

# COMMAND ----------

with open("experiment_config.yml", "r") as f:
    CONFIG = yaml.safe_load(f)

# Experiment
EXPERIMENT_NAME = CONFIG["experiment"]["name"]
RUN_NAME = CONFIG["experiment"]["run_name"]
MODEL_TO_DEPLOY = CONFIG["experiment"]["model_to_deploy"]
SEED = CONFIG["experiment"]["seed"]

# Model
ALGORITHM = CONFIG["model"]["algorithm"]
MODULE = CONFIG["model"]["module"]
HYPERPARAMS = CONFIG["model"]["hyperparameters"]

# Data
TEST_SIZE = CONFIG["data"]["test_size"]
INPUT_TABLE = CONFIG["data"]["input_table"]

# Registry
CATALOG = CONFIG["registry"]["catalog"]
SCHEMA = CONFIG["registry"]["schema"]
MODEL_NAME = CONFIG["registry"]["model_name"]
EXPERIMENT_PATH = CONFIG["registry"]["experiment_path"]

# Tags
TAGS = CONFIG["tags"]

print(f"Algoritmo: {MODULE}.{ALGORITHM}")
print(f"Deploy: {MODEL_TO_DEPLOY}")
print(f"Hiperparâmetros: {HYPERPARAMS}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Carregar Dados

# COMMAND ----------

# Exemplo com iris - substitua por spark.table(INPUT_TABLE) para dados reais
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = pd.Series(iris.target, name="target")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=SEED
)

print(f"Train: {X_train.shape}, Test: {X_test.shape}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Treinar Modelo

# COMMAND ----------

# Instancia o algoritmo dinamicamente a partir do config
module = importlib.import_module(MODULE)
AlgorithmClass = getattr(module, ALGORITHM)
model = AlgorithmClass(**HYPERPARAMS)

# Se deploy=True, treina no dataset completo
if MODEL_TO_DEPLOY:
    print("MODE: Deploy - treinando no dataset completo")
    model.fit(pd.concat([X_train, X_test]), pd.concat([y_train, y_test]))
else:
    print("MODE: Experimentação - treinando apenas no train set")
    model.fit(X_train, y_train)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Métricas

# COMMAND ----------

y_pred = model.predict(X_test)
metrics = {
    "accuracy": accuracy_score(y_test, y_pred),
    "precision": precision_score(y_test, y_pred, average="weighted"),
    "recall": recall_score(y_test, y_pred, average="weighted"),
    "f1_score": f1_score(y_test, y_pred, average="weighted"),
}
for k, v in metrics.items():
    print(f"  {k}: {v:.4f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Registrar no MLflow

# COMMAND ----------

from utils import generate_conda_env_from_requirements

conda_env = generate_conda_env_from_requirements("requirements.txt")

# COMMAND ----------

# Configurar experimento
mlflow.set_registry_uri("databricks-uc")
experiment_id = mlflow.set_experiment(EXPERIMENT_PATH)

owner_email = dbutils.notebook.entry_point.getDbutils().notebook().getContext().userName().get()

experiment_tags = {
    **TAGS,
    "owner": owner_email,
}
mlflow.set_experiment_tags(experiment_tags)

# COMMAND ----------

# Feature importance (se disponível)
importances = None
if hasattr(model, "feature_importances_"):
    importances = pd.DataFrame({
        "feature": X_train.columns.tolist(),
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False)

# COMMAND ----------

# Versionamento automático da run
runs = mlflow.search_runs(filter_string=f"tags.mlflow.runName LIKE '%{RUN_NAME}%'")
version = f"v{len(runs) + 1}"
full_run_name = f"{RUN_NAME}_{version}"

with mlflow.start_run(run_name=full_run_name):
    # Log modelo com ambiente conda
    mlflow.sklearn.log_model(
        artifact_path="model",
        sk_model=model,
        conda_env=conda_env,
        signature=infer_signature(X_train, model.predict(X_test[:1])),
    )

    # Hiperparâmetros
    mlflow.log_params(model.get_params())

    # Métricas
    for k, v in metrics.items():
        mlflow.log_metric(k, v)

    # Feature importance
    if importances is not None:
        mlflow.log_table(importances, "importances.json")
        mlflow.set_tag("feature_importance_metric", "MDI")

    # Tags
    mlflow.set_tag("model_framework", "sklearn")
    mlflow.set_tag("model_version", version)
    mlflow.set_tag("algorithm", ALGORITHM)
    mlflow.set_tag("deploy_mode", str(MODEL_TO_DEPLOY))

    # Log do notebook de treino
    mlflow.log_artifact("./training.py")

    run_id = mlflow.active_run().info.run_id
    print(f"Run registrada: {full_run_name} (id: {run_id})")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Registrar no Unity Catalog (se deploy=True)

# COMMAND ----------

if MODEL_TO_DEPLOY:
    from mlflow import register_model, MlflowClient

    client = MlflowClient()
    uc_model_name = f"{CATALOG}.{SCHEMA}.{MODEL_NAME}"
    model_uri = f"runs:/{run_id}/model"

    registered_version = register_model(model_uri, uc_model_name)
    client.set_registered_model_alias(uc_model_name, "dev", registered_version.version)

    print(f"Modelo registrado: {uc_model_name} @ dev (version {registered_version.version})")
else:
    print("Deploy desativado. Para registrar no UC, set model_to_deploy: True no experiment_config.yml")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Teste rápido de inferência

# COMMAND ----------

# Teste: carrega o modelo da run e prediz
model_uri = f"runs:/{run_id}/model"
loaded_model = mlflow.sklearn.load_model(model_uri)
test_pred = loaded_model.predict(X_test[:5])
print(f"Predições de teste: {test_pred}")
 

