import re
import yaml
from sys import version_info


def load_config(file_path):
    """Carrega um arquivo YAML e retorna como dict."""
    with open(file_path, "r") as f:
        return yaml.safe_load(f)


def generate_conda_env_from_requirements(filename="requirements.txt"):
    """
    Gera um dicionário de ambiente conda a partir de um requirements.txt.
    Todas as dependências DEVEM ter versão pinada com ==.

    Returns:
        dict: Ambiente conda compatível com mlflow.
    """
    with open(filename, "r") as f:
        lines = [line.strip() for line in f if line.strip() and not line.startswith("#")]

    version_regex = re.compile(r"(==)")
    pip_deps = []
    for line in lines:
        if not version_regex.search(line):
            raise ValueError(
                f"Pacote sem versão pinada: '{line}'. Use formato: pacote==versao"
            )
        pip_deps.append(line)

    python_version = f"{version_info.major}.{version_info.minor}.{version_info.micro}"

    return {
        "name": "inference_env",
        "channels": ["conda-forge"],
        "dependencies": [
            f"python={python_version}",
            "pip",
            {"pip": pip_deps},
        ],
    }


def get_model_from_registry(model_name, alias, catalog, schema):
    """
    Carrega modelo do Unity Catalog via MLflow.

    Args:
        model_name: Nome do modelo no registry
        alias: Alias (dev, staging, prod)
        catalog: Catálogo UC
        schema: Schema UC

    Returns:
        Modelo carregado via mlflow.pyfunc
    """
    import mlflow

    mlflow.set_registry_uri("databricks-uc")
    full_name = f"{catalog}.{schema}.{model_name}"
    model_uri = f"models:/{full_name}@{alias}"
    return mlflow.pyfunc.load_model(model_uri)