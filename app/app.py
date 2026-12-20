"""Demo: fake job posting detector (interfaz en inglés).

Ejecutar desde la raíz del repositorio:
    python app/app.py
"""
import os
import sys
from pathlib import Path

import gradio as gr

# Funciona en dos sitios: en el repositorio (app/app.py, con src/ un nivel arriba)
# y en Hugging Face Spaces (app.py y src/ en la misma carpeta).
AQUI = Path(__file__).resolve().parent
ROOT = AQUI if (AQUI / "src").exists() else AQUI.parent
sys.path.append(str(ROOT / "src"))
from fakejob.extraccion import ExtraccionError, desde_texto, desde_url  # noqa: E402
from fakejob.predictor import Detector  # noqa: E402


# (quien clonó el repo), se descargan los modelos una sola vez del Hugging Face Hub.
MODELS_REPO = os.getenv("MODELS_REPO", "cristianclc/fake-job-detector-models")
if os.getenv("MODELS_DIR"):
    MODELS_DIR = os.environ["MODELS_DIR"]
elif (ROOT / "models" / "ensamble.json").exists():
    MODELS_DIR = ROOT / "models"
else:
    from huggingface_hub import snapshot_download
    print(f"Downloading models from https://huggingface.co/{MODELS_REPO} (first run only)...")
    MODELS_DIR = snapshot_download(MODELS_REPO)

det = Detector(MODELS_DIR)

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

NO_SE = "Not sure"
SI_NO = ["Yes", "No", NO_SE]
ETIQUETAS = {
    "title": "Job title", "company_profile": "Company profile", "description": "Description",
    "requirements": "Requirements", "benefits": "Benefits",
    "has_company_logo": "Does the company show its logo?",
    "has_questions": "Does the process include screening questions?",
    "telecommuting": "Is it a remote job?",
    "employment_type": "Employment type", "required_experience": "Required experience",
    "required_education": "Required education", "function": "Job function",
}


# ---------------------------------------------------------------------------
# Conversión entre los valores de la interfaz y los del modelo
# ---------------------------------------------------------------------------
def _a_radio(v):
    return NO_SE if v is None else ("Yes" if v else "No")


def _de_radio(v, col):
    return {"Yes": 1.0, "No": 0.0}.get(v, float(NEUTRO.get(col, 0.0)))


def _a_dropdown(v, col):
    return v if v in OPCIONES[col] else NO_SE


def _rellenar_formulario(campos: dict):
    return ([campos.get(c, "") for c in TEXT_COLS]
            + [_a_radio(campos.get(c)) for c in BIN_COLS]
            + [_a_dropdown(campos.get(c), c) for c in CAT_COLS])


# ---------------------------------------------------------------------------
# Acciones de los botones
# ---------------------------------------------------------------------------
N_FORM = len(TEXT_COLS) + len(BIN_COLS) + len(CAT_COLS)


def extraer_de_texto(texto):
    if not (texto or "").strip():
        return ["Paste the job posting text first."] + [gr.update()] * N_FORM
    return (["Data extracted from the text. Review the form and fill in anything missing "
             "(especially the logo, which can't be inferred from text)."]
            + _rellenar_formulario(desde_texto(texto)))


def extraer_de_url(url):
    try:
        campos = desde_url((url or "").strip())
    except ExtraccionError as e:
        return [f"**Could not read the link.** {e}"] + [gr.update()] * N_FORM
    return (["Data extracted from the link. Review the form before analyzing."]
            + _rellenar_formulario(campos))


def analizar(*valores):
    textos = dict(zip(TEXT_COLS, valores[:5]))
    if not any(t.strip() for t in textos.values()):
        return {}, "Please fill in at least the job description."
    binarias = {c: _de_radio(v, c) for c, v in zip(BIN_COLS, valores[5:8])}
    categoricas = {c: (None if v == NO_SE else v) for c, v in zip(CAT_COLS, valores[8:])}

    r = det.predecir({**textos, **binarias, **categoricas})
    p = r["probabilidad"]
    veredicto = ("**Possible fraud.** Check this posting carefully before sharing any personal data."
                 if r["es_sospechoso"] else "**No clear signs of fraud detected.**")

    def _lineas(lista):
        return "\n".join(f"- {d['variable']} ({d['contribucion']:+.2f})" for d in lista) or "- (none)"

    md = f"""{veredicto}

| | Fraud probability |
|:--|--:|
| **Ensemble** (threshold {det.umbral:.0%}) | **{p:.1%}** |
| Logistic regression | {r['p_logreg']:.1%} |
| DistilBERT | {r['p_distilbert']:.1%} |

**What pushes this posting towards "fake"** (logistic regression):
{_lineas(r['explicacion']['hacia_falso'][:6])}

**What pushes it towards "real":**
{_lineas(r['explicacion']['hacia_real'][:6])}

<small>Model trained on English job postings from 2012-2014 (EMSCAD dataset). This is an
indicative aid, not proof of fraud.</small>
"""
    return {"Fake": p, "Real": 1 - p}, md


# ---------------------------------------------------------------------------
# Interfaz
# ---------------------------------------------------------------------------
with gr.Blocks(title="Fake Job Posting Detector") as demo:
    gr.Markdown("# Fake Job Posting Detector\n"
                "Paste the text of a job posting (in English) or a link to a job board, "
                "review the extracted data and click **Analyze**.")

    with gr.Tabs():
        with gr.Tab("Paste text"):
            entrada_texto = gr.Textbox(lines=12, label="Full job posting text",
                                       placeholder="Paste the full posting here, e.g. copied from LinkedIn.")
            btn_texto = gr.Button("Extract data")
        with gr.Tab("Link"):
            entrada_url = gr.Textbox(label="Job posting URL",
                                     placeholder="https://... (company career pages; LinkedIn is not supported)")
            btn_url = gr.Button("Extract data")

    estado = gr.Markdown()

    with gr.Accordion("Job posting data", open=True):
        textos = [gr.Textbox(label=ETIQUETAS[c], lines=n)
                  for c, n in zip(TEXT_COLS, [1, 3, 6, 3, 2])]
        with gr.Row():
            binarias = [gr.Radio(SI_NO, value=NO_SE, label=ETIQUETAS[c]) for c in BIN_COLS]
        with gr.Row():
            categoricas = [gr.Dropdown([NO_SE] + OPCIONES[c], value=NO_SE, label=ETIQUETAS[c])
                           for c in CAT_COLS]
    formulario = textos + binarias + categoricas

    btn_analizar = gr.Button("Analyze", variant="primary")
    with gr.Row():
        salida_prob = gr.Label(label="Probability")
        salida_md = gr.Markdown()

    btn_texto.click(extraer_de_texto, entrada_texto, [estado] + formulario)
    btn_url.click(extraer_de_url, entrada_url, [estado] + formulario)
    btn_analizar.click(analizar, formulario, [salida_prob, salida_md])


if __name__ == "__main__":
    demo.launch()
