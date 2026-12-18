import html
import re

import numpy as np
import pandas as pd
from ftfy import fix_text

TEXT_COLS = ["title", "company_profile", "description", "requirements", "benefits"]
CAT_COLS = ["employment_type", "required_experience", "required_education", "function"]
BIN_BASE = ["has_company_logo", "has_questions", "telecommuting"]

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
URL_RE = re.compile(r"(?:https?://|www\.)\S+")
PHONE_RE = re.compile(r"\+?\d[\d\s().-]{7,}\d")


def limpiar(t):
    t = html.unescape(fix_text(t or "")).replace("\xa0", " ")
    t = re.sub(r"([a-z])([A-Z])", r"\1 \2", t)
    return re.sub(r"\s+", " ", t).strip()


def anonimizar(t):
    """Los avisos reales traen emails/URLs/teléfonos de verdad; los convertimos
    al mismo formato que EMSCAD para que el modelo los 'reconozca'."""
    t = EMAIL_RE.sub("#EMAIL_0#", t)
    t = URL_RE.sub("#URL_0#", t)
    return PHONE_RE.sub("#PHONE_0#", t)


def construir_fila(campos: dict) -> pd.DataFrame:
    """campos: dict con los 5 textos + metavariables (las que falten se rellenan)."""
    f = {c: anonimizar(limpiar(campos.get(c, ""))) for c in TEXT_COLS}
    f["text"] = " ".join(f[c] for c in TEXT_COLS)
    for c in BIN_BASE:
        v = campos.get(c)
        f[c] = 0.0 if v is None or v == "" else float(v)
    for c in CAT_COLS:
        f[c] = campos.get(c) or "Desconocido"
    f["sin_perfil"] = int(f["company_profile"] == "")
    f["tiene_email"] = int("#EMAIL_" in f["text"])
    f["log_palabras"] = float(np.log1p(len(f["text"].split())))
    return pd.DataFrame([f])
