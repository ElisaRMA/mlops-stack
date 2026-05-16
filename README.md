# mlops-stack
repo with a complete CICD and pattern for mlops

Esse repositório demonstra uma esteira de mlops automatizada. Quero que continue o desenvolvimento. Seja simples. nao crie classes convolutas a nao ser que estritamente necessario. nao crie inumeros arquivos de config e utils que sejam chamados por um, depois outro, depois outro. nao quero ficar dançando entre arquivos pra entender o que esta acontecendo. 

Use como exemplo o repositorio @mlops-banking-money-out-6120cc53079ddaf205de80ec61c3ffa4d007111c.

Vou te dar uma descrições do que tem e do que queria melhorar. Mude o que for necessario mas antes me explique. Use padrões de mercado, boas praticas de mlops etc, mas nao deixe as coisas complexas JAMAIS. Primeiro, crie um planejamento do que sera feito e uma descrição detalhada do que sera cada arquivo.

product_1 é o exemplo de uma pasta que tera tudo de um produto/modelo. tudo deve estar dentro dela ou coisas que em teoria serviria pra todos os clientes pode estar fora. a ideia é que isso seja um template simples de como treinar um modelo e registrar usando mlflow mas sei que da forma como esta o yml nao é generico para o algoritmo. da pra pensar em formas de fazer isso. 

- templates/notebook_register.py e training.py -> mistura ambos. preciso que o template seja aplicado mas que as definições do treinamento sejam feitas pelo yml e o usuario, se quiser retreinar o modelo ou alterar algoritmo/parametros ele pode definir pelo yml. 

- product_description.md - aqui preciso da descrição do produto: pode ser generica porque estamos falando de um produto generico, mas preciso tbm da definição da SP do cliente/produto em questão. pode simular algo tipo 12345blabla. altera o bundle se precisar. Previso tbm das tags padrão do repositorio ja pre-preenchidas (mlops_client, mlops_product, mlops_category). esse arquivo vai servir pra preencher automaticamente as tags do tag.yml dentro do bundle. só nao sei como. 

- utils - quero colocar arquivos de mlflow, funcao pra gerar os requirements do mlflow, etc

- experiment_config - é o arquivo que ja pre define varias coisas durante treinamento. o arquivo training.py usa o experiment config pra criar um experimento, run name, se vai deployar modelo ou nao (se deploy for true ele reune o dado de treino validação e teste e retreina em cima de tudo), seed, etc. 

bundle_cicd.yml - action de cicd de bundle sem usar branch (DS as vezes nao sabe usar branch direito, se tem muitos clientes conplita, etc.)

- skills: quero uma skill pra ensinar como usar a combinação de experiment_config e training, pra retreinar o modelo ou treinar do zero com diferentes parametros

- no job.yml queria criar parametros mockados e gerar uma issue 

proximos passos:
- issues templates e PR templates: pra depois, nao sei como usar mas sinto que pode ser util dependendo da situação
- action de enriquecimento da PR com bundle
- template de FS

product_description.md - Previso tbm das tags padrão do repositorio ja pre-preenchidas (mlops_client, mlops_product, mlops_category). esse arquivo vai servir pra preencher automaticamente as tags do tag.yml dentro do bundle. só nao sei como. . Queria tbm que em algum local definissimos quais as tags padrão do repositorio e que alguns checks basicos de PR pra verificar se esta tudo no padrão.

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


