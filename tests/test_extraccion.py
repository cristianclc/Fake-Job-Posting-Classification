import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
from fakejob.extraccion import (ExtraccionError, desde_jobposting, desde_texto, desde_url,
                                jobposting_desde_html)

AVISO = """Senior Data Analyst
About Acme
Acme builds tools for logistics.
About the role
You will analyze data. Full-time, remote friendly.
Requirements
Bachelor's degree in statistics. 5+ years of experience.
What we offer
Health insurance.
"""

HTML = """<html><script type="application/ld+json">
{"@context": "https://schema.org", "@graph": [
  {"@type": "Organization"},
  {"@type": "JobPosting", "title": "Accountant",
   "description": "<p>Do books.</p><h3>Qualifications</h3><p>CPA certification</p>",
   "employmentType": ["PART_TIME"], "jobLocationType": "TELECOMMUTE",
   "hiringOrganization": {"@type": "Organization", "name": "X", "logo": "https://x/logo.png"},
   "jobBenefits": "Free lunch"}]}
</script></html>"""


def test_texto_se_reparte_por_secciones():
    r = desde_texto(AVISO)
    assert r["title"] == "Senior Data Analyst"
    assert "logistics" in r["company_profile"]
    assert "analyze data" in r["description"]
    assert "Bachelor" in r["requirements"]
    assert "Health" in r["benefits"]


def test_texto_adivina_metadatos():
    r = desde_texto(AVISO)
    assert r["employment_type"] == "Full-time"
    assert r["telecommuting"] == 1
    assert r["required_education"] == "Bachelor's Degree"
    assert r["has_company_logo"] is None          # no se puede saber desde el texto


def test_jsonld_jobposting():
    r = desde_jobposting(jobposting_desde_html(HTML))
    assert r["title"] == "Accountant"
    assert r["requirements"] == "CPA certification"
    assert r["benefits"] == "Free lunch"
    assert r["employment_type"] == "Part-time"
    assert r["telecommuting"] == 1
    assert r["has_company_logo"] == 1


def test_pagina_sin_jsonld():
    with pytest.raises(ExtraccionError):
        jobposting_desde_html("<html><body>Hola</body></html>")


def test_linkedin_bloqueado():
    with pytest.raises(ExtraccionError, match="LinkedIn"):
        desde_url("https://www.linkedin.com/jobs/view/123")
