# Detector de ofertas de trabajo falsas

Clasificador de avisos de empleo **reales vs. fraudulentos** usando NLP: un baseline de **TF-IDF + Regresión Logística**, un **Transformer (DistilBERT)** ajustado con PyTorch, y un **ensamble** de ambos.

> **Resultado principal (test):** el ensamble alcanza **PR-AUC 0,916** y **F1 0,851** sobre la clase fraudulenta, con una prevalencia de solo ~5%.

[Enlace Github-Pages](https://cristianclc.github.io/Fake-Job-Posting-Classification/)

---

Las ofertas de trabajo falsas se usan para robar datos personales o dinero a personas que buscan empleo. El objetivo es estimar la probabilidad de que un aviso sea fraudulento a partir de su texto y de algunos metadatos.

El reto principal es el **fuerte desbalance de clases**: solo el **4,8%** de los avisos son falsos. Un modelo que dijera siempre "real" tendría un 95% de accuracy y no serviría para nada. Por eso todas las decisiones se toman con **PR-AUC** y **F1 de la clase fraudulenta**.

## Demo

![Demo del detector de ofertas falsas](reports/figures/demo.gif)

La aplicación permite pegar el texto de una oferta de trabajo (en inglés) o el enlace a un portal de empleo que publique datos estructurados (JSON-LD `JobPosting`). Extrae automáticamente los campos que usa el modelo, deja que el usuario los revise en un formulario y devuelve:

- La probabilidad de fraude del ensamble y la de cada modelo por separado (Regresión Logística y DistilBERT).
- Las variables que más empujan la predicción hacia "falso" y hacia "real".

## Datos

[Real or Fake Job Posting Prediction](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction) (Kaggle), basado en el dataset **EMSCAD** de la Universidad del Egeo.

- 17.880 avisos en inglés (2012–2014), 866 fraudulentos.
- Campos de texto: `title`, `company_profile`, `description`, `requirements`, `benefits`.
- Metadatos: `has_company_logo`, `has_questions`, `telecommuting`, `employment_type`, `required_experience`, `required_education`, `function`, etc.


## Hallazgos del EDA

- **Duplicados:** 2.294 registros duplicados. Se eliminaron **antes** de separar los datos para evitar *data leakage*.
- **Perfil de empresa:** ~70% de los avisos falsos no tienen `company_profile`, frente a una proporción mucho menor en los reales.
- **Logo:** el 15% de los avisos sin logo de empresa son fraudulentos (3 veces la tasa base).
- **Contacto directo:** el 20,1% de los avisos falsos incluye un email, frente al 6,8% de los reales.
- **Largo:** los avisos falsos tienden a ser más cortos y menos detallados.
- **Funciones de mayor riesgo:** Administrative (18%), Financial Analyst (15%), Accounting/Auditing (13%).

Ninguna señal aislada separa bien las clases, de ahí la necesidad de un modelo que las combine.

## Metodología

1. **Limpieza:** corrección de codificación (`ftfy`), entidades HTML y palabras pegadas. Se conservan los tokens anonimizados `#URL_…#`, `#EMAIL_…#` y `#PHONE_…#`.
2. **Split estratificado 70/15/15** (train / validación / test), guardado en CSV para que todos los modelos usen exactamente los mismos datos.
3. **Baseline:** TF-IDF (1–2-gramas) + Regresión Logística con `class_weight="balanced"`. Se compararon dos versiones, **solo texto** y **texto + metavariables**, ajustando `C` y el peso del bloque de metavariables con validación cruzada de 5 folds sobre train.
4. **DistilBERT:** fine-tuning de `distilbert-base-uncased` (3 épocas, lr 2e-5, máx. 512 tokens) con pérdida ponderada por clase. Se seleccionó la mejor época por PR-AUC en validación.
5. **Ensamble:** promedio ponderado de las probabilidades de ambos modelos. El peso y el umbral se eligen en validación.
6. **Evaluación:** los umbrales se eligen en **validación**. El **test se usa una sola vez**, al final.

## Resultados (test)

| Modelo | Umbral | PR-AUC | F1 | Precisión | Recall |
|:--|--:|--:|--:|--:|--:|
| TF-IDF + LogReg + Metavariables | 0,67 | 0,901 | 0,838 | 0,912 | 0,776 |
| DistilBERT (solo texto) | 0,95 | 0,869 | 0,841 | 0,932 | 0,766 |
| **Ensamble (0.8·LogReg + 0.2·DistilBERT)** | 0,71 | **0,916** | **0,851** | **0,943** | 0,776 |


### Matriz de confusión - Baseline
![Matrices de confusión](reports/figures/cm_baseline.png)

### Matriz de confusión - DistilBERT
![Matrices de confusión](reports/figures/cm_distilbert.png)


### Conclusiones

- **Un modelo lineal con buenas variables iguala a un Transformer.** La diferencia en PR-AUC entre LogReg y DistilBERT no es significativa (IC95% bootstrap de la diferencia: [-0,012; 0,063]). DistilBERT lo consigue usando solo el texto.

- **Las metavariables solo ayudaron tras ajustar su escala.** Sin ponderar el bloque de metavariables, empeoraban el modelo (PR-AUC 0,799 frente a 0,870 en validación).

- **El ensamble obtiene el mejor resultado**, porque los dos modelos cometen errores distintos. (IC95% bootstrap de la diferencia entre ensemble y Baseline: 0.015  IC95% [0.004, 0.030]).

- **DistilBERT tiende a la sobreconfianza.** El val loss sube en la última época mientras que PR-AUC y F1 siguen mejorando, y el umbral óptimo es alto (0,95).

## Estructura del repositorio

```
├── datos                    # CSV original de Kaggle
│   └── procesados/           # datos limpios y splits (no versionado)
├── models/                  # modelos entrenados (no versionado; ver Hugging Face Hub)
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_baseline.ipynb
│   ├── 03_distilbert.ipynb
│   └── 04_comparacion.ipynb
├── reports/
│   ├── figures/             # matrices de confusión y gráficos
│   └── tabla_resultados.csv
├── src/fakejob/             # código reutilizable (preprocesamiento y predictor)
├── app/                     # demo con Gradio
├── requirements.txt
└── README.md
```

### Ejecutar la demo en local

Requisitos: Python 3.10 o superior.

```bash
git clone https://github.com/cristianclc/fake-job-detector.git
cd fake-job-detector

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
python app/app.py
```

Abre `http://127.0.0.1:7860` en el navegador.

La primera vez, la aplicación descarga automáticamente los modelos entrenados (unos 270 MB) desde [Hugging Face Hub](https://huggingface.co/TU_USUARIO/fake-job-detector-models) y los guarda en caché, así que las siguientes ejecuciones arrancan más rápido. No hace falta GPU: la predicción en CPU tarda uno o dos segundos por aviso.

## Limitaciones

- **Solo para avisos en inglés.**
- El test tiene ~120 avisos fraudulentos.
- Es un proyecto educativo: la probabilidad es una ayuda orientativa y no una prueba de fraude.

## Tecnologías

Python · pandas · scikit-learn · PyTorch · Hugging Face Transformers · Gradio

## Autor

**Cristian Linero** · [GitHub](https://github.com/cristianclc) 
