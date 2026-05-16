# mlops-stack
repo with a complete CICD and pattern for mlops

Esse repositório demonstra uma esteira de mlops automatizada. 

Proximos passos:
- issues templates e PR templates: issue template para automatizar atualização de parametros de bundle ou automatizar atualizações de código sem necessidade de PR (avaliar)
- action de enriquecimento da PR com bundle
- template e fluxo de FS 
- actions de quality checks basicos de PR 
    - segue padrao de tags?
    - segue boas praticas de pinar código?
    - segue padrão de mlflow?
    - etc

---

## 📁 Estrutura Final

```
mlops-stack/
├── README.md
├── .github/
│   ├── workflows/
│   │   └── bundle_cicd.yml
│   └── PULL_REQUEST_TEMPLATE.md
├── repo_config.yml
├── product_1/
│   ├── databricks.yml
│   ├── product_description.md
│   ├── bundle/
│   │   ├── inference_job.job.yml
│   │   └── tags.yml
│   └── src/
│       ├── experiment_config.yml
│       ├── training.py
│       ├── inference.py
│       ├── utils.py
│       └── requirements.txt
└── .copilot/
    └── instructions/
        └── training_workflow.md
```

## 📄 Descrição Detalhada de Cada Arquivo

| Arquivo | Propósito |
|---------|-----------|
| **`repo_config.yml`** | Define as tags padrão obrigatórias do repositório (`mlops_client`, `mlops_product`, `mlops_category`). É a fonte única de verdade para validação na PR. |
| **`product_1/product_description.md`** | Descrição do produto, Service Principal do cliente (mockada: `sp-12345-client-abc`), e as tags preenchidas. Fonte de verdade legível; os mesmos valores são definidos como `variables` no `databricks.yml`. |
| **`product_1/bundle/tags.yml`** | Tags do bundle usando variáveis nativas do bundle (`${var.mlops_client}`, etc). Referenciado pelo `databricks.yml`. |
| **`product_1/bundle/inference_job.job.yml`** | Job de inferência com parâmetros mockados (`ENVIRONMENT`, `MODEL_ALIAS`). Inclui comentário para geração de issue. |
| **`product_1/src/experiment_config.yml`** | Painel de controle do DS: nome do experimento, run_name, seed, flag de deploy, algoritmo (ex: `RandomForestClassifier`), hiperparâmetros como dict, dados de entrada. O DS muda aqui para retreinar com novos parâmetros. |
| **`product_1/src/training.py`** | Notebook Databricks que lê o config, treina o modelo (algoritmo vem do config), registra no MLflow com conda_env, métricas, feature importance, e opcionalmente registra no Unity Catalog. Combina o antigo `notebook_register.py` + `training.py`. |
| **`product_1/src/inference.py`** | Carrega modelo do registry, aplica inferência nos dados, salva resultados. |
| **`product_1/src/utils.py`** | Funções utilitárias: `load_config`, `generate_conda_env_from_requirements`, `get_model_from_registry`. |
| **`product_1/src/requirements.txt`** | Dependências com versão pinada (obrigatório `==`). |
| **`.github/workflows/bundle_cicd.yml`** | GitHub Action que roda `databricks bundle validate` e `deploy` baseado em paths alterados. Sem necessidade de branches — roda em push para main. |
| **`.github/PULL_REQUEST_TEMPLATE.md`** | Checklist de PR: tags preenchidas? config atualizado? requirements pinados? |
| **`.copilot/instructions/training_workflow.md`** | Skill/instrução ensinando o fluxo: "mude o `experiment_config.yml`, rode `training.py`, pronto". |

## 🏗️ Decisões de Design

### 1. Config genérico para algoritmo
Ao invés de hardcodar parâmetros específicos como `n_estimators`, o `experiment_config.yml` define:
```yaml
model:
  algorithm: RandomForestClassifier
  module: sklearn.ensemble
  hyperparameters:
    n_estimators: 300
    class_weight: balanced
```
O `training.py` instancia dinamicamente via `getattr(module, algorithm)(**hyperparameters)`. Assim qualquer algoritmo sklearn (ou compatível) funciona sem alterar código.

### 2. Tags via variables nativas do bundle
As tags são definidas como `variables` no `databricks.yml` e referenciadas no `tags.yml` com `${var.mlops_client}`. Sem scripts extras. O `product_description.md` documenta os mesmos valores de forma legível. O check na PR valida que os valores no `product_description.md` e no `databricks.yml` são consistentes e que as tags obrigatórias do `repo_config.yml` estão preenchidas.

### 3. CI/CD sem branches
A GitHub Action roda em `push` para `main` filtrando por path (`product_*/`). Cada push valida e deploya o bundle do produto alterado. DS não precisa lidar com branches — faz commit direto ou via PR simples.

### 4. Templates eliminados
O `templates/notebook_register.py` é absorvido pelo `training.py` de cada produto. O código de registro MLflow vive integrado ao treino, não em arquivo separado. Menos arquivos, menos confusão.

### 5. Deploy flag no config
Se `experiment.model_to_deploy: True`, o `training.py` junta treino+validação+teste, retreina no dataset completo, e registra o modelo no Unity Catalog com alias. Se `False`, apenas treina e loga métricas (modo experimentação).


