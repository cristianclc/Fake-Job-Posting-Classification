import sys
from pathlib import Path
import numpy as np, pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]          
sys.path.append(str(ROOT / "src"))
from fakejob.predictor import Detector

COLS = ["title", "company_profile", "description", "requirements", "benefits",
        "has_company_logo", "has_questions", "telecommuting",
        "employment_type", "required_experience", "required_education", "function"]

# models/ y data/ no están en GitHub: si faltan, el test se salta en vez de fallar
@pytest.mark.skipif(not (ROOT / "models" / "ensamble.json").exists(),
                    reason="Modelos no disponibles localmente")
def test_detector_reproduce_notebooks():
    det = Detector(ROOT / "models")
    test = pd.read_csv("datos/procesados/test.csv")
    r = test[test.fraudulent == 1].iloc[0]
    out = det.predecir(r.fillna("").to_dict())
    print(f"{out['probabilidad']:.1%}")
    for lado in ["hacia_falso", "hacia_real"]:
        print(f"\n{lado}:")
        for d in out["explicacion"][lado]:
            print(f"  {d['contribucion']:+.2f}  {d['variable']}")