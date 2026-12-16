---
title: "Detector de ofertas de trabajo falsas"
subtitle: "Clasificación de avisos de empleo con NLP: TF-IDF, DistilBERT y un ensamble de ambos"
author: "Cristian"
toc: false
---

## Resumen

Las ofertas de trabajo falsas se usan para robar datos personales o dinero a quienes buscan empleo. Este proyecto estima la probabilidad de que un aviso sea fraudulento a partir de su texto y de algunos metadatos, comparando un modelo clásico de machine learning con un Transformer.

El reto principal es el **desbalance de clases**: solo el 4,8% de los avisos son falsos. Por eso los modelos se evalúan con **PR-AUC** y **F1 de la clase fraudulenta**, y no con accuracy.

**Resultado principal:** en el conjunto de test, el ensamble alcanza un **PR-AUC de 0,916** y un **F1 de 0,851**.

## Datos

[Real or Fake Job Posting Prediction](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction) (Kaggle), basado en el dataset EMSCAD: 17.880 avisos en inglés publicados entre 2012 y 2014, de los cuales 866 son fraudulentos.

## Notebooks

| Notebook | Contenido |
|:--|:--|
| [01. Análisis exploratorio](notebooks/01_eda.ipynb) | Balance de clases, duplicados, valores faltantes, largo de los textos, variables categóricas y vocabulario característico de cada clase. |
| [02. Baseline](notebooks/02_baseline.ipynb) | TF-IDF + Regresión Logística, con y sin metavariables, ajustada con validación cruzada. |
| [03. DistilBERT](notebooks/03_distilbert.ipynb) | Fine-tuning de un Transformer con PyTorch y Hugging Face, con pérdida ponderada por clase. |
| [04. Comparación](notebooks/04_comparacion.ipynb) | Evaluación final en test, ensamble de ambos modelos e intervalos de confianza por bootstrap. |

## Resultados en test

| Modelo | Umbral | PR-AUC | F1 | Precisión | Recall |
|:--|--:|--:|--:|--:|--:|
| TF-IDF + LogReg + Metavariables | 0,67 | 0,901 | 0,838 | 0,912 | 0,776 |
| DistilBERT (solo texto) | 0,95 | 0,869 | 0,841 | 0,932 | 0,766 |
| **Ensamble** | 0,71 | **0,916** | **0,851** | **0,943** | 0,776 |

![Matriz de confusión del baseline en test](reports/figures/cm_baseline.png)

## Conclusiones

- **Un modelo lineal con buenas variables iguala a un Transformer.** La diferencia en PR-AUC entre la Regresión Logística y DistilBERT no es estadísticamente significativa (IC95% bootstrap: [-0,012; 0,063]), y DistilBERT lo consigue usando solo el texto.
- **Las metavariables solo aportan cuando se controla su escala.** Sin ponderarlas frente al bloque de TF-IDF, empeoraban el modelo.
- **El ensamble obtiene el mejor resultado**, porque los dos modelos cometen errores distintos.
- **Los hallazgos del EDA se confirman:** la ausencia de perfil de empresa y de logo, los emails de contacto directo y los textos cortos son señales de fraude, aunque ninguna basta por sí sola.

## Limitaciones

- Los datos son de 2012 a 2014 y de una sola plataforma, así que los patrones de fraude actuales pueden ser distintos.
- El modelo solo funciona con avisos en inglés.
- El test contiene unos 120 avisos fraudulentos, por lo que diferencias pequeñas entre modelos no son concluyentes.

## Código

El código completo y las instrucciones para reproducir el proyecto están en el [repositorio de GitHub](https://github.com/cristianclc/Fake-Job-Posting-Classification).
