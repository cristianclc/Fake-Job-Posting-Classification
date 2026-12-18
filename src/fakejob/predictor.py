import json, joblib, torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from .preprocessing import construir_fila
from .explicacion import explicar_logreg

class Detector:
    def __init__(self, models_dir="models"):
        d = Path(models_dir)
        self.lr   = joblib.load(d / "logreg_meta.joblib")
        self.tok  = AutoTokenizer.from_pretrained(d / "distilbert-final")
        self.bert = AutoModelForSequenceClassification.from_pretrained(d / "distilbert-final").eval()
        cfg = json.load(open(d / "ensamble.json"))
        self.a, self.umbral = cfg["peso_logreg"], cfg["umbral"]

    @torch.no_grad()
    def _p_bert(self, texto):
        enc = self.tok(texto, truncation=True, max_length=512, return_tensors="pt")
        return torch.softmax(self.bert(**enc).logits, -1)[0, 1].item()

    def predecir(self, campos: dict) -> dict:
        fila  = construir_fila(campos)
        p_lr  = float(self.lr.predict_proba(fila)[0, 1])
        p_bert = self._p_bert(fila.loc[0, "text"])
        p = self.a * p_lr + (1 - self.a) * p_bert
        return {"probabilidad": p, "es_sospechoso": p >= self.umbral,
                "p_logreg": p_lr, "p_distilbert": p_bert,
                "explicacion": explicar_logreg(self.lr, fila),     
                "fila": fila}