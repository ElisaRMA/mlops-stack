# Databricks notebook source
# MAGIC %md
# MAGIC # Inferência
# MAGIC
# MAGIC Carrega o modelo do Unity Catalog e aplica nas novas observações.

# COMMAND ----------

# MAGIC %pip install -r ./requirements.txt -qq
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

import os
import yaml
import mlflow
from pyspark.sql.functions import struct, col, current_timestamp

# Fix path
notebook_dir = "/Workspace" + os.path.dirname(
    dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
)
os.chdir(notebook_dir)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Parâmetros

# COMMAND ----------

from py4j.protocol import Py4JJavaError

try:
    ENVIRONMENT = dbutils.widgets.get("ENVIRONMENT")
    MODEL_ALIAS = dbutils.widgets.get("MODEL_ALIAS")
    INPUT_TABLE = dbutils.widgets.get("INPUT_TABLE")
    OUTPUT_TABLE = dbutils.widgets.get("OUTPUT_TABLE")
except Py4JJavaError:
    # Defaults para execução manual/dev
    with open("experiment_config.yml", "r") as f:
        config = yaml.safe_load(f)
    ENVIRONMENT = "dev"
    MODEL_ALIAS = "dev"
    INPUT_TABLE = config["data"]["input_table"]
    OUTPUT_TABLE = "catalog.schema.predictions_table"

print(f"Environment: {ENVIRONMENT}, Alias: {MODEL_ALIAS}")
print(f"Input: {INPUT_TABLE}, Output: {OUTPUT_TABLE}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Carregar Modelo

# COMMAND ----------

with open("experiment_config.yml", "r") as f:
    config = yaml.safe_load(f)

CATALOG = config["registry"]["catalog"]
SCHEMA = config["registry"]["schema"]
MODEL_NAME = config["registry"]["model_name"]

mlflow.set_registry_uri("databricks-uc")
model_full_name = f"{CATALOG}.{SCHEMA}.{MODEL_NAME}"
model_uri = f"models:/{model_full_name}@{MODEL_ALIAS}"

print(f"Carregando modelo: {model_uri}")
loaded_model = mlflow.pyfunc.spark_udf(spark, model_uri=model_uri)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Inferência

# COMMAND ----------

inference_df = spark.table(INPUT_TABLE)

# Aplicar predições
feature_cols = [c for c in inference_df.columns if c not in ("id", "target", "updated_at")]
predictions_df = inference_df.withColumn(
    "prediction", loaded_model(struct(*[col(c) for c in feature_cols]))
).withColumn("predicted_at", current_timestamp())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Salvar Resultados

# COMMAND ----------

if ENVIRONMENT == "dev":
    display(predictions_df.limit(20))
    print(f"[DEV] Salvaria em: {OUTPUT_TABLE}")
else:
    predictions_df.write.mode("append").saveAsTable(OUTPUT_TABLE)
    print(f"[PROD] Salvo em: {OUTPUT_TABLE}")
