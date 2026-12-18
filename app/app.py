"""Demo: detector de ofertas de trabajo falsas.

Ejecutar desde la raíz del repositorio:
    python app/app.py
"""
import os
import sys
from pathlib import Path

import gradio as gr

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
from fakejob.extraccion import ExtraccionError, desde_texto, desde_url  # noqa: E402
from fakejob.predictor import Detector  # noqa: E402

det = Detector(os.getenv("MODELS_DIR", ROOT / "models"))

TEXT_COLS = ["title", "company_profile", "description", "requirements", "benefits"]
BIN_COLS = ["has_company_logo", "has_questions", "telecommuting"]
CAT_COLS = ["employment_type", "required_experience", "required_education", "function"]

# Las opciones de los desplegables salen del propio modelo: así solo se ofrecen
# categorías que el one-hot conoce.
_prep = det.lr.named_steps["prep"]
_cat = _prep.named_transformers_["cat"]
OPCIONES = {c: sorted(str(x) for x in cats if str(x) != "Desconocido")
            for c, cats in zip(CAT_COLS, _cat.categories_)}

# "No lo sé" en una binaria = la media de train. Tras el StandardScaler vale 0,
# así que esa variable no empuja ni hacia "falso" ni hacia "real".
_num = _prep.named_transformers_["num"]
NEUTRO = dict(zip(_num.feature_names_in_, _num.mean_))

NO_SE = "No lo sé"
SI_NO = ["Sí", "No", NO_SE]
ETIQUETAS = {
    "title": "Título", "company_profile": "Perfil de la empresa", "description": "Descripción",
    "requirements": "Requisitos", "benefits": "Beneficios",
    "has_company_logo": "¿La empresa muestra su logo?",
    "has_questions": "¿El proceso incluye preguntas de selección?",
    "telecommuting": "¿Es un trabajo remoto?",
    "employment_type": "Tipo de empleo", "required_experience": "Experiencia requerida",
    "required_education": "Educación requerida", "function": "Función",
}


# Conversión entre los valores de la interfaz y los del modelo
# ---------------------------------------------------------------------------
def _a_radio(v):
    return NO_SE if v is None else ("Sí" if v else "No")


def _de_radio(v, col):
    return {"Sí": 1.0, "No": 0.0}.get(v, float(NEUTRO.get(col, 0.0)))


def _a_dropdown(v, col):
    return v if v in OPCIONES[col] else NO_SE


def _rellenar_formulario(campos: dict):
    return ([campos.get(c, "") for c in TEXT_COLS]
            + [_a_radio(campos.get(c)) for c in BIN_COLS]
            + [_a_dropdown(campos.get(c), c) for c in CAT_COLS])


# Acciones de los botones
# ---------------------------------------------------------------------------
N_FORM = len(TEXT_COLS) + len(BIN_COLS) + len(CAT_COLS)


def extraer_de_texto(texto):
    if not (texto or "").strip():
        return ["Pega primero el texto del aviso."] + [gr.update()] * N_FORM
    return (["Datos extraídos del texto. Revisa el formulario y completa lo que falte "
             "(sobre todo el logo, que el texto no permite saber)."]
            + _rellenar_formulario(desde_texto(texto)))


def extraer_de_url(url):
    try:
        campos = desde_url((url or "").strip())
    except ExtraccionError as e:
        return [f"**No se pudo leer el enlace.** {e}"] + [gr.update()] * N_FORM
    return (["Datos extraídos del enlace. Revisa el formulario antes de analizar."]
            + _rellenar_formulario(campos))


def analizar(*valores):
    textos = dict(zip(TEXT_COLS, valores[:5]))
    if not any(t.strip() for t in textos.values()):
        return {}, "Completa al menos la descripción del aviso."
    binarias = {c: _de_radio(v, c) for c, v in zip(BIN_COLS, valores[5:8])}
    categoricas = {c: (None if v == NO_SE else v) for c, v in zip(CAT_COLS, valores[8:])}

    r = det.predecir({**textos, **binarias, **categoricas})
    p = r["probabilidad"]
    veredicto = ("**Posible fraude.** Revisa la oferta con cuidado antes de enviar tus datos."
                 if r["es_sospechoso"] else "**No se detectan señales claras de fraude.**")

    def _lineas(lista):
        return "\n".join(f"- {d['variable']} ({d['contribucion']:+.2f})" for d in lista) or "- (ninguna)"

    md = f"""{veredicto}

| | Probabilidad de fraude |
|:--|--:|
| **Ensamble** (umbral {det.umbral:.0%}) | **{p:.1%}** |
| Regresión logística | {r['p_logreg']:.1%} |
| DistilBERT | {r['p_distilbert']:.1%} |

**Lo que más acerca el aviso a "falso"** (regresión logística):
{_lineas(r['explicacion']['hacia_falso'][:6])}

**Lo que más lo acerca a "real":**
{_lineas(r['explicacion']['hacia_real'][:6])}

<small>Modelo entrenado con avisos en inglés de 2012-2014 (EMSCAD). Es una ayuda orientativa,
no una prueba de fraude.</small>
"""
    return {"Falso": p, "Real": 1 - p}, md


# Interfaz
# ---------------------------------------------------------------------------
with gr.Blocks(title="Detector de ofertas de trabajo falsas") as demo:
    gr.Markdown("# Detector de ofertas de trabajo falsas\n"
                "Pega el texto de una oferta (en inglés) o el enlace a un portal de empleo, "
                "revisa los datos y pulsa **Analizar**.")

    with gr.Tabs():
        with gr.Tab("Pegar texto"):
            entrada_texto = gr.Textbox(lines=12, label="Texto completo del aviso",
                                       placeholder="Copia aquí la oferta completa, por ejemplo desde LinkedIn.")
            btn_texto = gr.Button("Extraer datos")
        with gr.Tab("Enlace"):
            entrada_url = gr.Textbox(label="Enlace a la oferta",
                                     placeholder="https://... (páginas de empleo de empresas; LinkedIn no es compatible)")
            btn_url = gr.Button("Extraer datos")

    estado = gr.Markdown()

    with gr.Accordion("Datos del aviso", open=True):
        textos = [gr.Textbox(label=ETIQUETAS[c], lines=n)
                  for c, n in zip(TEXT_COLS, [1, 3, 6, 3, 2])]
        with gr.Row():
            binarias = [gr.Radio(SI_NO, value=NO_SE, label=ETIQUETAS[c]) for c in BIN_COLS]
        with gr.Row():
            categoricas = [gr.Dropdown([NO_SE] + OPCIONES[c], value=NO_SE, label=ETIQUETAS[c])
                           for c in CAT_COLS]
    formulario = textos + binarias + categoricas

    btn_analizar = gr.Button("Analizar", variant="primary")
    with gr.Row():
        salida_prob = gr.Label(label="Probabilidad")
        salida_md = gr.Markdown()

    btn_texto.click(extraer_de_texto, entrada_texto, [estado] + formulario)
    btn_url.click(extraer_de_url, entrada_url, [estado] + formulario)
    btn_analizar.click(analizar, formulario, [salida_prob, salida_md])


if __name__ == "__main__":
    demo.launch()
