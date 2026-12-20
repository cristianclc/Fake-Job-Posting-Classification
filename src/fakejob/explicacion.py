import numpy as np
from scipy import sparse

NOMBRES_META = {
    "has_company_logo": "Has company logo",
    "has_questions": "Has screening questions",
    "telecommuting": "Remote job",
    "sin_perfil": "Missing company profile",
    "tiene_email": "Contains a contact email",
    "log_palabras": "Posting length",
    "employment_type": "Employment type",
    "required_experience": "Required experience",
    "required_education": "Required education",
    "function": "Job function",
}


def _nombre_legible(nombre: str, fila) -> str:
    bloque, _, resto = nombre.partition("__")
    if bloque == "tfidf":
        return f'Text: "{resto}"'
    if bloque == "num":
        valor = fila.iloc[0][resto]
        if resto == "log_palabras":
            return f"{NOMBRES_META[resto]} ({int(round(np.expm1(valor)))} words)"
        texto = {1: "yes", 0: "no"}.get(valor, "not specified")   # la app usa la media si "No lo sé"
        return f"{NOMBRES_META.get(resto, resto)}: {texto}"
    if bloque == "cat":
        # OneHotEncoder nombra las columnas "<columna>_<categoría>"
        for col, legible in NOMBRES_META.items():
            if resto.startswith(col + "_"):
                cat = resto[len(col) + 1:]
                cat = {"infrequent_sklearn": "rare category",
                       "Desconocido": "not specified"}.get(cat, cat)
                return f"{legible}: {cat}"
    return nombre


def explicar_logreg(pipeline, fila, top: int = 8) -> dict:
    """Devuelve las variables que más empujan hacia 'falso' y hacia 'real'.

    pipeline: el Pipeline guardado (prep + clf).
    fila: DataFrame de una fila, el que construye `construir_fila`.
    """
    prep, clf = pipeline.named_steps["prep"], pipeline.named_steps["clf"]
    X = prep.transform(fila)
    X = sparse.csr_matrix(X)
    nombres = prep.get_feature_names_out()
    coef = clf.coef_[0]

    idx, vals = X.indices, X.data            # solo las variables presentes en este aviso
    contrib = vals * coef[idx]
    orden = np.argsort(contrib)

    def _lista(posiciones):
        return [{"variable": _nombre_legible(nombres[idx[i]], fila),
                 "contribucion": float(contrib[i])} for i in posiciones]

    hacia_falso = [i for i in orden[::-1] if contrib[i] > 0][:top]
    hacia_real = [i for i in orden if contrib[i] < 0][:top]
    return {"hacia_falso": _lista(hacia_falso),
            "hacia_real": _lista(hacia_real),
            "intercepto": float(clf.intercept_[0])}
