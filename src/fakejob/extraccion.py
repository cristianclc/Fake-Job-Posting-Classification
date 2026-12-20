"""Extrae los campos que usa el Detector a partir de:
  - un texto pegado por el usuario (de cualquier sitio, incluido LinkedIn), o
  - un enlace a un portal de empleo abierto que publique datos JSON-LD `JobPosting`.

Todo lo que no se puede deducir se devuelve como None, para que la interfaz
se lo pida al usuario en vez de inventarlo.
"""
import json
import re
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

# ---------------------------------------------------------------------------
# Categorías tal como aparecen en EMSCAD (el modelo solo conoce estas)
# ---------------------------------------------------------------------------
EMPLOYMENT_TYPES = ["Full-time", "Part-time", "Contract", "Temporary", "Other"]
EXPERIENCE_LEVELS = ["Internship", "Entry level", "Associate", "Mid-Senior level",
                     "Director", "Executive", "Not Applicable"]
EDUCATION_LEVELS = ["Unspecified", "High School or equivalent", "Some High School Coursework",
                    "Some College Coursework Completed", "Associate Degree", "Bachelor's Degree",
                    "Master's Degree", "Doctorate", "Professional", "Certification", "Vocational"]

DOMINIOS_BLOQUEADOS = {"linkedin.com", "www.linkedin.com", "lnkd.in"}

# ---------------------------------------------------------------------------
# 1) Texto pegado
# ---------------------------------------------------------------------------
# Encabezados típicos de cada sección (en minúsculas, inicio de línea)
# El orden importa: "About the role" debe ir a description antes que "About <empresa>"
SECCIONES = {
    "description": r"(job description|the role|about the (role|job|position|opportunity)|"
                   r"responsibilities|key responsibilities|what you('ll)? do|your role)",
    "requirements": r"(requirements|qualifications|what you('ll)? need|what we('re| are) looking for|"
                    r"skills|who you are|must have)",
    "benefits": r"(benefits|perks|what we offer|we offer|compensation|why join us)",
    "company_profile": r"(about (us|the company|the team|[a-z0-9&' ]{2,30})|who we are|company (overview|description))",
}
_HEADER_RE = {k: re.compile(rf"^\s*{v}\s*:?\s*$", re.I) for k, v in SECCIONES.items()}


def _seccion_de(linea: str):
    """Devuelve el campo al que corresponde una línea-encabezado, o None."""
    if len(linea) > 60:            # un encabezado es corto
        return None
    for campo, rx in _HEADER_RE.items():
        if rx.match(linea):
            return campo
    return None


def _adivinar_categoria(texto: str, patrones: dict):
    for valor, rx in patrones.items():
        if re.search(rx, texto, re.I):
            return valor
    return None


PATRONES_EMPLEO = {
    "Part-time": r"\bpart[- ]time\b",
    "Contract": r"\b(contract|freelance|contractor)\b",
    "Temporary": r"\b(temporary|temp|seasonal)\b",
    "Full-time": r"\bfull[- ]time\b",
}
PATRONES_EXPERIENCIA = {
    "Internship": r"\b(intern|internship)\b",
    "Executive": r"\b(c-level|chief [a-z]+ officer|executive)\b",
    "Director": r"\bdirector\b",
    "Entry level": r"\b(entry[- ]level|junior|graduate|no experience)\b",
    "Mid-Senior level": r"\b(senior|sr\.|lead|\d+\+? years)\b",
}
PATRONES_EDUCACION = {
    "Doctorate": r"\b(ph\.?d|doctorate)\b",
    "Master's Degree": r"\b(master'?s|msc|m\.s\.|mba)\b",
    "Bachelor's Degree": r"\b(bachelor'?s|b\.?sc|b\.s\.|b\.a\.|undergraduate degree)\b",
    "Associate Degree": r"\bassociate'?s? degree\b",
    "High School or equivalent": r"\b(high school|ged|diploma)\b",
    "Certification": r"\b(certification|certified|certificate)\b",
}


def desde_texto(texto: str) -> dict:
    """Reparte un aviso pegado en los 5 campos de texto y adivina metavariables.

    - La primera línea no vacía se toma como título.
    - Si hay encabezados reconocibles ("Requirements", "Benefits"...), el texto
      se reparte por secciones; lo demás va a `description`.
    """
    lineas = [l.strip() for l in (texto or "").splitlines()]
    lineas = [l for l in lineas if l]
    campos = {"title": "", "company_profile": "", "description": "",
              "requirements": "", "benefits": ""}
    if not lineas:
        return {**campos, **_metadatos_vacios()}

    campos["title"] = lineas[0]
    actual = "description"
    partes = {k: [] for k in campos}
    for linea in lineas[1:]:
        sec = _seccion_de(linea)
        if sec:
            actual = sec
            continue
        partes[actual].append(linea)
    for k, v in partes.items():
        if k != "title":
            campos[k] = "\n".join(v)

    completo = "\n".join(lineas)
    meta = _metadatos_vacios()
    meta["employment_type"] = _adivinar_categoria(completo, PATRONES_EMPLEO)
    meta["required_experience"] = _adivinar_categoria(completo, PATRONES_EXPERIENCIA)
    meta["required_education"] = _adivinar_categoria(completo, PATRONES_EDUCACION)
    if re.search(r"\b(remote|work from home|wfh|telecommut\w*)\b", completo, re.I):
        meta["telecommuting"] = 1
    return {**campos, **meta}


def _metadatos_vacios() -> dict:
    # None = "no lo sé": la interfaz se lo pregunta al usuario
    return {"has_company_logo": None, "has_questions": None, "telecommuting": None,
            "employment_type": None, "required_experience": None,
            "required_education": None, "function": None}


# ---------------------------------------------------------------------------
# 2) Enlace a un portal abierto (JSON-LD JobPosting)
# ---------------------------------------------------------------------------
class ExtraccionError(Exception):
    pass


MAPA_EMPLEO = {"FULL_TIME": "Full-time", "PART_TIME": "Part-time", "CONTRACTOR": "Contract",
               "TEMPORARY": "Temporary", "INTERN": "Other", "VOLUNTEER": "Other",
               "PER_DIEM": "Other", "OTHER": "Other"}


def _html_a_texto(html_str: str) -> str:
    return BeautifulSoup(html_str or "", "html.parser").get_text("\n").strip()


def _buscar_jobposting(nodo):
    """Recorre el JSON-LD (puede ser dict, lista o tener @graph) y devuelve el JobPosting."""
    if isinstance(nodo, list):
        for n in nodo:
            r = _buscar_jobposting(n)
            if r:
                return r
    elif isinstance(nodo, dict):
        tipo = nodo.get("@type")
        tipos = tipo if isinstance(tipo, list) else [tipo]
        if "JobPosting" in tipos:
            return nodo
        if "@graph" in nodo:
            return _buscar_jobposting(nodo["@graph"])
    return None


def _texto_de(valor) -> str:
    """Los campos JSON-LD pueden ser str, lista o dict: los aplanamos a texto."""
    if valor is None:
        return ""
    if isinstance(valor, list):
        return "\n".join(_texto_de(v) for v in valor)
    if isinstance(valor, dict):
        return _texto_de(valor.get("description") or valor.get("name") or "")
    return _html_a_texto(str(valor))


def jobposting_desde_html(html_str: str) -> dict:
    soup = BeautifulSoup(html_str, "html.parser")
    for tag in soup.find_all("script", type="application/ld+json"):
        try:
            datos = json.loads(tag.string or "")
        except json.JSONDecodeError:
            continue
        jp = _buscar_jobposting(datos)
        if jp:
            return jp
    raise ExtraccionError("This page does not publish structured job data (JobPosting). "
                          "Please copy and paste the posting text instead.")


def desde_jobposting(jp: dict) -> dict:
    org = jp.get("hiringOrganization") or {}
    if isinstance(org, list):
        org = org[0] if org else {}

    descripcion = _texto_de(jp.get("description"))
    # La descripción suele traer también requisitos y beneficios: la repartimos
    base = desde_texto((jp.get("title") or "") + "\n" + descripcion)

    campos = {
        "title": (jp.get("title") or "").strip(),
        "company_profile": base["company_profile"] or _texto_de(org.get("description")),
        "description": base["description"],
        "requirements": base["requirements"] or _texto_de(
            jp.get("qualifications") or jp.get("skills") or jp.get("experienceRequirements")),
        "benefits": base["benefits"] or _texto_de(jp.get("jobBenefits")),
    }

    meta = {k: base[k] for k in _metadatos_vacios()}
    tipo = jp.get("employmentType")
    tipo = tipo[0] if isinstance(tipo, list) and tipo else tipo
    if isinstance(tipo, str):
        meta["employment_type"] = MAPA_EMPLEO.get(tipo.upper().replace("-", "_"), meta["employment_type"])
    if str(jp.get("jobLocationType", "")).upper() == "TELECOMMUTE":
        meta["telecommuting"] = 1
    logo = org.get("logo") if isinstance(org, dict) else None
    meta["has_company_logo"] = 1 if logo else None   # sin logo en JSON-LD no prueba que no tenga
    return {**campos, **meta}


def desde_url(url: str, timeout: int = 10) -> dict:
    dominio = urlparse(url).netloc.lower()
    if not dominio:
        raise ExtraccionError("The link is not valid.")
    if dominio in DOMINIOS_BLOQUEADOS or dominio.endswith(".linkedin.com"):
        raise ExtraccionError("LinkedIn does not allow automated reading of its job posts. "
                              "Please copy and paste the posting text instead.")
    try:
        r = requests.get(url, timeout=timeout,
                         headers={"User-Agent": "fake-job-detector/1.0 (educational project)"})
        r.raise_for_status()
    except requests.RequestException as e:
        raise ExtraccionError(f"Could not open the link ({e.__class__.__name__}).") from e
    return desde_jobposting(jobposting_desde_html(r.text))
