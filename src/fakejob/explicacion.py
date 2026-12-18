import numpy as np
from scipy import sparse

NOMBRES_META = {
    "has_company_logo": "Tiene logo de empresa",
    "has_questions": "Incluye preguntas de selección",
    "telecommuting": "Trabajo remoto",
    "sin_perfil": "Sin perfil de empresa",
    "tiene_email": "Incluye un email de contacto",
    "log_palabras": "Largo del aviso",
    "employment_type": "Tipo de empleo",
    "required_experience": "Experiencia requerida",
    "required_education": "Educación requerida",
    "function": "Función",
}


def _nombre_legible(nombre: str, fila) -> str:
    bloque, _, resto = nombre.partition("__")
    if bloque == "tfidf":
        return f'Texto: "{resto}"'
    if bloque == "num":
        valor = fila.iloc[0][resto]
        if resto == "log_palabras":
            return f"{NOMBRES_META[resto]} ({int(round(np.expm1(valor)))} palabras)"
        texto = {1: "sí", 0: "no"}.get(valor, "no indicado")   # la app usa la media si "No lo sé"
        return f"{NOMBRES_META.get(resto, resto)}: {texto}"
    if bloque == "cat":
        # OneHotEncoder nombra las columnas "<columna>_<categoría>"
        for col, legible in NOMBRES_META.items():
            if resto.startswith(col + "_"):
                cat = resto[len(col) + 1:]
                cat = {"infrequent_sklearn": "categoría poco frecuente",
                       "Desconocido": "no indicado"}.get(cat, cat)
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
