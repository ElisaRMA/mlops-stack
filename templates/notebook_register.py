# Databricks notebook source
# MAGIC %md
# MAGIC # Registro do modelo na Databricks
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC
# MAGIC
# MAGIC - **Autor:** Elisa Ribeiro (elisa.vedovatti@stone.com.br)
# MAGIC - **Runtime utilizado:** 16.4 LTS ML
# MAGIC - **Local do experimento MLflow:** /Workspace/mlops/squad/{projeto_ml}/experiments

# COMMAND ----------

# MAGIC %md
# MAGIC ATENÇÂO: o exemplo utiliza o iris model e pandas. Evite pandas caso seus dados de input sejam muito grandes e prefira utilizar pyspark. Ao fim do notebook um exemplo de como executar um modelo usando pyspark

# COMMAND ----------

# MAGIC %md
# MAGIC ## Treino do modelo

# COMMAND ----------

# MUITO importante - evita gerar runs aleatorias e automaticas quando treinar modelo
# somente uma run vai ser criada, com o nome escolhido, local escolhido, com controle
import mlflow
mlflow.autolog(disable=True)

# COMMAND ----------

# MAGIC %md
# MAGIC Tem pacotes específicos que vai usar que não estão no cluster por padrão? Instale manualmente, sem pinar versão, verifique a versão que foi instalada e que é compatível com o que existe no cluster e, por ultimo, pine a versão no requirements
# MAGIC

# COMMAND ----------

# MAGIC %pip install -r ./requirements.txt
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# Import de libs padrão
import sklearn
import numpy
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sys import version_info
import mlflow
from mlflow.models import infer_signature
import traceback
from sklearn import set_config
import os
import sys
import pyspark.sql.functions as F

python_version = f"{version_info.major}.{version_info.minor}.{version_info.micro}"
print(f"Python version: {python_version}")
print(f"scikit-learn version: {sklearn.__version__}")
print(f"numpy version: {numpy.__version__}")
print(f"pandas version: {pd.__version__}")
print(f"mlflow version: {mlflow.__version__}")

# COMMAND ----------

# Load iris dataset
iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=42
)

# Train model
iris_model = RandomForestClassifier(random_state=42)
iris_model.fit(X_train, y_train)

# COMMAND ----------

prediction = pd.DataFrame({
    "species": iris_model.predict(X_test[[10]])
})

prediction

# COMMAND ----------

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

y_pred = iris_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="weighted")
recall = recall_score(y_test, y_pred, average="weighted")
f1_score = f1_score(y_test, y_pred, average="weighted")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Configuração do ambiente
# MAGIC

# COMMAND ----------

CATALOG_NAME = "stoneco-production-mlops-dev"
SCHEMA_NAME = "models_mlops" # modifique o schema! Mude para o schema do seu time
MODEL_NAME = 'meu_modelo_exemplo' # modifique o nome

# COMMAND ----------

# configura a tracking uri para o databricks unity catalog
mlflow.set_registry_uri("databricks-uc")

# Descrição: Semelhante ao cabeçalho do notebook, com mais informações

experiment_description = f"""
Descrição
- **Autor:** SEU NOME (seu.email@stone.com.br)
- **Documentação do modelo:** https://allstone.atlassian.net/wiki/spaces/D/pages/8315310056/MLOps+Diretrizes+MLflow
- **Repositório:** https://github.com/stone-payments/mlops-products
- **Código de treinamento:** https://github.com/stone-payments/mlops-products/treino.py
- **Local do experimento MLflow:** /Workspace/mlops/squad/seu-grupo/experiments
"""

owner_email = dbutils.notebook.entry_point.getDbutils().notebook().getContext().userName().get()

# Tags do experimento
# usaremos essas tags para permitir que vocês consigam ter uma auditoria dos modelos produtivos na plataforma
tags = {
    "mlops_client": "<seu-grupo-databricks>",
    "owner": owner_email, # email do responsável pelo treinamento
    "slack_channel": "<canal-slack-de-contato-com-mlops>",
    "mlflow.note.content": experiment_description,
}

# Cria o experimento caso nao exista e seta as tags
EXPERIMENT_NAME = f"mlops_{MODEL_NAME}"
experiment_id = mlflow.set_experiment(f"/Workspace/mlops/squad/example/experiments/{EXPERIMENT_NAME}")
mlflow.set_experiment_tags(tags)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Criação do experimento, run e registro do modelo

# COMMAND ----------

import re
from sys import version_info


def generate_conda_env_from_requirements(filename="requirements.txt"):
    """
    Generates a CONDA environment dictionary from a requirements.txt file that
    must contain packages with specified versions using '=', '==', '>', '<', '>=', or '<='.
    Parameters:
    - filename: str, optional (default is 'requirements.txt')
        Path to the requirements.txt file.
    Returns:
    - dict: A dictionary suitable for creating a CONDA environment.
    Raises:
    - ValueError: If any package listed in the requirements.txt file does not specify a version.
    """
    def parse_requirements(filename):
        with open(filename, "r") as file:
            lines = file.readlines()
            pip_deps = []
            # Regex to match version specifiers
            version_specifiers_regex = re.compile(r"(==)") ## só ==
            for line in lines:
                stripped_line = line.strip()
                if not version_specifiers_regex.search(stripped_line):
                    raise ValueError(
                        f"Package without a version specifier found: '{stripped_line}'. All packages must specify a version using '=', '==', '~=', '>', '<', '>=', or '<='."
                    )
                pip_deps.append(stripped_line)
        return pip_deps

    # Python version for the environment
    PYTHON_VERSION = f"{version_info.major}.{version_info.minor}.{version_info.micro}"

    # Parsing requirements.txt to get the list of dependencies
    PIP_DEPENDENCIES = parse_requirements(filename)

    # Constructing the CONDA_ENV dictionary
    conda_env = {
        "name": "inference_env",
        "channels": ["conda-forge"],
        "dependencies": [
        f"python={PYTHON_VERSION}",
        {
            "pip": PIP_DEPENDENCIES,
        },
            ],
        }
    return conda_env


# COMMAND ----------

# Parseia o requirements e adiciona no conda_env
conda_env_generated = generate_conda_env_from_requirements("/Workspace/Users/elisa.vedovatti@stone.com.br/notebooks_onboarding/requirements.txt")
conda_env_generated

# COMMAND ----------


# não mudar nome das colunas!
importances = pd.DataFrame({
        "feature": load_iris().feature_names,
        "importance": iris_model.feature_importances_
    }).sort_values("importance", ascending=False)


# COMMAND ----------

# Primeira coisa a ser feita é criação do experimento e da run

# Configura o nome da run programaticamente - se não quiser mudar o nome
runs = mlflow.search_runs(filter_string=f"tags.mlflow.runName LIKE '%{MODEL_NAME}%'")
run_count = len(runs)
version = f"v{run_count+1}"

# um apelido extra pra run, que descreve o que foi feito
extra_info = 'primeiro_registro'

run_name = f"{MODEL_NAME}_{version}_{extra_info}"
with mlflow.start_run(run_name=f'{run_name}'):
    # Log Wrapper
    mlflow.sklearn.log_model(
        artifact_path="model", # esse é o nome da pasta dentro de artefatos
        sk_model=iris_model,
        conda_env=conda_env_generated,

        # O formato esperado de entrada e saída do modelo
        signature = infer_signature(
            X_train,
            iris_model.predict(X_test[[10]])))

    # ------------- OBRIGATÓRIOS ------------- #
    # Log dos hiperparâmetros e threshold do modelo
    mlflow.log_params(iris_model.get_params())

    # Log das metricas - em inglês seguindo convenções
    mlflow.log_metric('accuracy', accuracy)
    mlflow.log_metric('precision', precision)
    mlflow.log_metric('recall', recall)
    mlflow.log_metric('f1_score', f1_score)

    # metrica de importancia de features
    # o importance sera usado para termos observabiliade e facilitar futuras otimizações de custo
    mlflow.set_tag('feature_importance_metric', "MDI")

    # loga feature importante
    mlflow.log_table(importances, 'importances.json')

    mlflow.set_tag('model', 'sklearn')
    mlflow.set_tag('model_version', version)

    # loga as tabelas usadas para treinar, testar e validar o modelo
    mlflow.set_tag('master_table',
                   "`stoneco-production-mlops-dev`.mlops.master")

    # log do notebook atual! mlflow já fornece, porém não protege o códigod e ser deletado
    mlflow.log_artifact("./model_registration_from_training.py")

    # ------------- OPCIONAL ------------- #
    mlflow.log_param('parametro_personalizado', 0.666)

    # Se desejar, pode logar imagens, pdfs, pequenos csvs, etc.
    mlflow.log_artifact('./mlops_esta_de_olho.jpg')
    mlflow.log_artifact('./dados.csv')

    # Se quiser extrair a run logo após o registro, execute esse código e usa a run_id no teste.
    run_id = mlflow.active_run().info.run_id

# COMMAND ----------

import mlflow
experiment_path = "/Workspace/mlops/squad/example/experiments/mlops_meu_modelo_exemplo"
experiment = mlflow.get_experiment_by_name(experiment_path)
display(experiment)

# COMMAND ----------

from mlflow import MlflowClient

mlflow.set_registry_uri("databricks-uc")
client = MlflowClient()

# Busca a última run do experimento
experiment_path = "/Workspace/mlops/squad/example/experiments/mlops_meu_modelo_exemplo"
experiment = mlflow.get_experiment_by_name(experiment_path)
runs = client.search_runs(experiment.experiment_id, order_by=["start_time DESC"], max_results=1)
last_run = runs[0] if runs else None


# COMMAND ----------

last_run

# COMMAND ----------

model_name = f"{CATALOG_NAME}.{SCHEMA_NAME}.mlops_{MODEL_NAME}"
latest_version = client.get_latest_versions(model_name, stages=["None", "dev", "prod"])
registered_run_id = latest_version[0].run_id if latest_version else None

registered_run = client.get_run(registered_run_id) if registered_run_id else None
registered_run

# COMMAND ----------


# Busca a run onde o modelo foi registrado
model_name = f"{CATALOG_NAME}.{SCHEMA_NAME}.mlops_{MODEL_NAME}"
latest_version = client.get_latest_versions(model_name, stages=["None", "dev", "prod"])
registered_run_id = latest_version[0].run_id if latest_version else None

last_run_id = last_run.info.run_id if last_run else None

print("Last run_id:", last_run_id)
print("Registered model run_id:", registered_run_id)

# COMMAND ----------

# MAGIC %md
# MAGIC ![image_1772226304648.png](./image_1772226304648.png "image_1772226304648.png")

# COMMAND ----------

# MAGIC %md
# MAGIC ![image_1772226328451.png](./image_1772226328451.png "image_1772226328451.png")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Testando a inferencia no mesmo ambiente

# COMMAND ----------

print('RUN_ID:', run_id)

# COMMAND ----------

# se o artifact_path fosse outro nome, substitua model por esse nome.
model_uri = f'runs:/{run_id}/model'

model = mlflow.sklearn.load_model(model_uri)
model.predict(X_test)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Registrando o modelo
# MAGIC Depois de testar a inferencia vamos registrar

# COMMAND ----------

from mlflow import register_model
from mlflow import MlflowClient

mlflow.set_registry_uri("databricks-uc")
client = MlflowClient()

# Defina o nome do modelo no formato <catalog>.<schema>.<model_name>
# Mantenha o mlops_ no nome do modelo, assim mlops consegue automatizar observabilidade
uc_model_name = f"{CATALOG_NAME}.{SCHEMA_NAME}.mlops_{MODEL_NAME}"

# Obtenha o run_id da última run ativa
model_uri = f"runs:/{run_id}/model"

# Registre o modelo no Unity Catalog
version = register_model(model_uri, uc_model_name)

# Aplica o alias 'dev' ao modelo com a versão obtida no momento do registro.
# Para registrar modelo em hml e prod é necessario executar um job com run_as utilizando a SP
# correspondente. Nesse momento, troque o alias para hml ou prod, dependendo do ambiente

client.set_registered_model_alias(uc_model_name, "dev", version.version)

# COMMAND ----------

# para dar permissão ao grupo, após o modelo ser registrado, caso contrário outras pessoas não poderão registrar novas versões
# em dev essa permissão é necessária, em hml e prod, pelo registro ser via SP, não há necessidade.
w = WorkspaceClient()
w.registered_models.update(
        full_name=uc_model_name,
        owner="<seu grupo>",
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## Teste denovo o modelo registrado, simulando código de inferencia em prod.
# MAGIC Se realizar esse teste em outro notebook, melhor ainda. Basta utilizar o mesmo runtime, instalar o requirements, carregar o modelo. Se qualquer erro ocorrer, pode ser problemas de dependencias de biblioteca
# MAGIC

# COMMAND ----------

# PRECISA REINICIAR O CLUSTER. FAÇA POR AQUI OU PELA UI EM 'NEW SESSION'
dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %pip install -r ./requirements.txt -qq
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# Import de libs padrão
import sklearn
import numpy
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sys import version_info
import mlflow
from mlflow.models import infer_signature
import traceback
from sklearn import set_config
import os
import sys

# COMMAND ----------

CATALOG_NAME = "stoneco-production-mlops-dev"
SCHEMA_NAME = "models_mlops" # modifique o schema! Mude para o schema do seu time
MODEL_NAME = 'meu_modelo_exemplo' # modifique o nome

# COMMAND ----------

mlflow.set_registry_uri('databricks-uc')

model = f"{CATALOG_NAME}.{SCHEMA_NAME}.mlops_{MODEL_NAME}"
loaded_uc_model = mlflow.sklearn.load_model(f"models:/{model}@dev")

# COMMAND ----------

iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=42
)

loaded_uc_model.predict(X_test)

# COMMAND ----------

model = f"{CATALOG_NAME}.{SCHEMA_NAME}.mlops_{MODEL_NAME}"
model_uri = f"models:/{model}@dev"
loaded_uc_model = mlflow.sklearn.load_model(model_uri)

# COMMAND ----------

import mlflow
from pyspark.sql.functions import struct, col

model_uri = 'runs:/5c98d8d41e814d1e85447fa8a6f0d7a4/model'
model = f"{CATALOG_NAME}.{SCHEMA_NAME}.mlops_{MODEL_NAME}"
model_uri = f"models:/{model}@dev"


iris_sparkdf = spark.createDataFrame(pd.DataFrame(X_test))

# carrega como um spark udf
loaded_model = mlflow.pyfunc.spark_udf(spark, model_uri=model_uri)

# predição em dataframe spark
iris_sparkdf.withColumn('predictions', loaded_model(struct(*map(col, iris_sparkdf.columns))))

# COMMAND ----------