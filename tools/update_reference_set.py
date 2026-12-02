"""Replace five obsolete topic references with verified published-paper PDFs.

Only the explicitly named five files in Reference Papers are replaced. The
previous bytes are preserved in a provenance ZIP before replacement. No model,
prepared EEG archive, experiment output, or Kaggle resource is touched.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import zipfile

import pymupdf
import requests

ROOT = Path(__file__).resolve().parents[1]
REFERENCES = ROOT.parent / "Reference Papers"
PROVENANCE = ROOT / "results" / "provenance"
REPLACEMENTS = [
    {
        "old": "08_gitgan_inter_subject_transfer_mi.pdf",
        "new": "08_eeg_generative_methods_review.pdf",
        "title": "Virtual Electroencephalogram Acquisition: A Review on Electroencephalogram Generative Methods",
        "doi": "10.3390/s25103178",
        "url": "https://mdpi-res.com/d_attachment/sensors/sensors-25-03178/article_deploy/sensors-25-03178.pdf",
        "copy_type": "publisher version of record",
        "publication_date": "2025-05-18",
    },
    {
        "old": "11_open_domain_generalization_meta_learning.pdf",
        "new": "11_eeg_preprocessing_decoding_performance.pdf",
        "title": "How EEG preprocessing shapes decoding performance",
        "doi": "10.1038/s42003-025-08464-3",
        "url": "https://www.nature.com/articles/s42003-025-08464-3.pdf",
        "copy_type": "publisher version of record",
        "publication_date": "2025-07-10",
    },
    {
        "old": "18_selective_cross_subject_riemannian_transfer_mi.pdf",
        "new": "18_mi_augmentation_methods_evaluation.pdf",
        "title": "Influence of EEG Signal Augmentation Methods on Classification Accuracy of Motor Imagery Events",
        "doi": "10.3390/s26041258",
        "url": "https://mdpi-res.com/d_attachment/sensors/sensors-26-01258/article_deploy/sensors-26-01258.pdf",
        "copy_type": "publisher version of record",
        "publication_date": "2026-02-14",
    },
    {
        "old": "19_fair_selective_classification_sufficiency.pdf",
        "new": "19_eeg_reference_preprocessing_order_effects.pdf",
        "title": "Irreversible functional network deformation induced by preprocessing scheme order in multivariate EEG recordings",
        "doi": "10.3389/fninf.2026.1907920",
        "url": "https://www.frontiersin.org/journals/neuroinformatics/articles/10.3389/fninf.2026.1907920/pdf",
        "copy_type": "publisher version of record",
        "publication_date": "2026-09-28",
    },
    {
        "old": "20_bayesian_mi_classification_reject_option.pdf",
        "new": "20_trust_gated_eeg_augmentation.pdf",
        "title": "Trust-gated synthetic EEG augmentation reduces performance drops when generalizing to new patients",
        "doi": "10.1038/s41746-026-02778-0",
        "url": "https://www.nature.com/articles/s41746-026-02778-0.pdf",
        "copy_type": "publisher version of record",
        "publication_date": "2026-05-25",
    },
]


def normalized(value):
    return re.sub(r"[^a-z0-9]", "", value.lower())


def fetch(spec):
    response = requests.get(spec["url"], timeout=90)
    response.raise_for_status()
    content = response.content
    if not content.startswith(b"%PDF-"):
        raise ValueError(f"Not a PDF: {spec['url']}")
    with pymupdf.open(stream=content, filetype="pdf") as document:
        if document.is_encrypted or len(document) < 5:
            raise ValueError("Encrypted or unexpectedly short paper")
        texts = [page.get_text() for page in document]
        text = normalized(" ".join(texts))
        if normalized(spec["title"]) not in text or normalized(spec["doi"]) not in text:
            raise ValueError(f"Title/DOI mismatch for {spec['new']}")
        if any(len(t.strip()) < 30 for t in texts):
            raise ValueError(f"Blank/unreadable page in {spec['new']}")
        if "references" not in text:
            raise ValueError("Reference section not found")
        pages = len(document)
    publication = requests.get(
        "https://api.crossref.org/works/" + spec["doi"], timeout=45
    )
    publication.raise_for_status()
    metadata = publication.json()["message"]
    if metadata["type"] != "journal-article" or normalized(metadata["title"][0]) != normalized(spec["title"]):
        raise ValueError("Crossref journal publication identity mismatch")
    if "hal.science" in spec["url"]:
        record = requests.get(
            "https://api.archives-ouvertes.fr/search/",
            params={"q": "halId_s:hal-03853329", "fl": "docType_s,peerReviewing_s,doiId_s", "wt": "json"},
            timeout=45,
        )
        record.raise_for_status()
        deposited = record.json()["response"]["docs"][0]
        if deposited.get("docType_s") != "ART" or deposited.get("peerReviewing_s") != "1":
            raise ValueError("HAL record is not marked as peer-reviewed journal article")
    return spec, content, {
        **spec, "pages": pages, "bytes": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
        "journal": metadata.get("container-title"),
        "crossref_type": metadata["type"],
        "crossref_published": metadata.get("published"),
        "validation": "PDF parsed on every page; nonblank text, title, DOI, references and journal identity checked; no proof against source omissions",
    }


def main():
    if len(list(REFERENCES.glob("*.pdf"))) != 20:
        raise ValueError("Expected exactly 20 starting reference PDFs")
    if all((REFERENCES / s["new"]).is_file() for s in REPLACEMENTS):
        print("The five published-paper replacements are already present; no changes made.")
        return
    for spec in REPLACEMENTS:
        old = (REFERENCES / spec["old"]).resolve()
        if old.parent != REFERENCES.resolve() or not old.is_file():
            raise ValueError(f"Expected old paper is missing: {old}")
        if (REFERENCES / spec["new"]).exists():
            raise FileExistsError(spec["new"])
    # All network and content checks finish before any original file is removed.
    with ThreadPoolExecutor(max_workers=5) as executor:
        fetched = list(executor.map(fetch, REPLACEMENTS))
    PROVENANCE.mkdir(parents=True, exist_ok=True)
    backup = PROVENANCE / "superseded_reference_papers.zip"
    if backup.exists():
        raise FileExistsError("Refusing to overwrite reference provenance")
    originals = {s["old"]: (REFERENCES / s["old"]).read_bytes() for s in REPLACEMENTS}
    with zipfile.ZipFile(backup, "x", zipfile.ZIP_DEFLATED) as archive:
        for name, content in originals.items():
            archive.writestr(name, content)
    with zipfile.ZipFile(backup) as archive:
        if any(archive.read(n) != b for n, b in originals.items()):
            raise ValueError("Reference backup verification failed")
    committed = []
    try:
        for spec, content, _ in fetched:
            path = REFERENCES / spec["new"]
            with path.open("xb") as handle:
                handle.write(content)
            if path.read_bytes() != content:
                raise ValueError("Written PDF differs from download")
            committed.append(path)
        for name in originals:
            path = (REFERENCES / name).resolve()
            assert path.parent == REFERENCES.resolve()
            path.unlink()
        if len(list(REFERENCES.glob("*.pdf"))) != 20:
            raise ValueError("The final reference count is not 20")
    except BaseException:
        for name, content in originals.items():
            (REFERENCES / name).write_bytes(content)
        for path in committed:
            if path.is_relative_to(REFERENCES):
                path.unlink(missing_ok=True)
        raise
    inventory = [{"file": p.name, "bytes": p.stat().st_size,
                  "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                 for p in sorted(REFERENCES.glob("*.pdf"))]
    report = {"checked_utc": datetime.now(timezone.utc).isoformat(),
              "reference_folder": str(REFERENCES), "count": len(inventory),
              "replacements": [entry for _, _, entry in fetched],
              "inventory": inventory, "superseded_backup": str(backup),
              "project_code_or_kaggle_changed": False}
    (PROVENANCE / "reference_set.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"count": len(inventory), "folder": str(REFERENCES),
                      "replacements": [{k: v for k, v in record.items() if k in ("new", "pages", "copy_type", "doi")}
                                       for _, _, record in fetched]}, indent=2))


if __name__ == "__main__":
    main()
