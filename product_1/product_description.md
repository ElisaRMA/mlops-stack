---
# Tags do produto (devem ser iguais às variables do databricks.yml)
tags:
  mlops_client: "client-abc"
  mlops_product: "product_1"
  mlops_category: "classification"

# Service Principals
service_principals:
  hml: "sp-12345-client-abc-hml"
  prod: "sp-67890-client-abc-prod"
---

# Product 1 - Classificação Genérica

## Descrição
Modelo de classificação supervisionada para o cliente `client-abc`. Utiliza dados tabulares para predição de categorias.

## Service Principals
| Ambiente | SP |
|----------|-----|
| Homologação | `sp-12345-client-abc-hml` |
| Produção | `sp-67890-client-abc-prod` |

## Dados
- **Input de treino:** `catalog.schema.training_table`
- **Input de inferência:** `catalog.schema.inference_table`
- **Output de inferência:** `catalog.schema.predictions_table`

## Modelo
- **Registry:** `catalog.schema.mlops_product_1`
- **Experimento MLflow:** `/Workspace/mlops/squad/client-abc/experiments/mlops_product_1`

## Responsáveis
- **Owner:** ds@empresa.com
- **Slack:** #mlops-client-abc
