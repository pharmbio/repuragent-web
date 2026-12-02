'''The published case studies: three real runs, shown beside the live workspace.

The transcripts and files are copied from the study's trace archive into
`case_studies/` and served as they are. Nothing here is generated: the catalog below
only says which folder holds what, and the file lists are read from disk, so a
file added to a run's `output/` appears without a code change.
'''

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from fastapi import APIRouter
from fastapi.staticfiles import StaticFiles

from app.config import CASE_STUDIES_ROOT

CASE_FILES_PATH = "/case-files"

CASE_STUDIES: List[Dict[str, Any]] = [
    {
        "id": "aml",
        "title": "Acute myeloid leukemia",
        "kicker": "End-to-end repurposing",
        "summary": (
            "One request, one run: build a disease knowledge graph, retrieve candidate drugs, "
            "predict ADMET properties, score and rank them, and return the top 20 for "
            "experimental testing."
        ),
        "runs": [
            {"id": "aml", "label": "Full run", "folder": "case_study_1_AML", "transcript": "case_study_1.html"},
        ],
    },
    {
        "id": "covid19",
        "title": "COVID-19",
        "kicker": "Agent as an assistant to experimentalists",
        "summary": (
            "A phenotypic SARS-CoV-2 screen of about 5,000 compounds, worked in four sequential "
            "stages: integrate and normalise the primary assays, repeat under an added "
            "constraint, normalise the validation readouts, then rank the 74 validation hits "
            "and write dossiers for the top five."
        ),
        "source": {
            "label": "Original study (Elin et al.)",
            "url": "https://doi.org/10.14293/iDR.25.010EA",
        },
        "runs": [
            {"id": "primary", "label": "1 · Primary screen", "folder": "case_study_2_COVID19/primary_screen", "transcript": "case_study_2_primary.html"},
            {"id": "constrain", "label": "2 · Primary, constrained", "folder": "case_study_2_COVID19/primary_screen_constrain", "transcript": "case_study_2_primary_constrain.html"},
            {"id": "validation", "label": "3 · Validation screen", "folder": "case_study_2_COVID19/validation_screen", "transcript": "case_study_2_validation.html"},
            {"id": "final", "label": "4 · Final selection", "folder": "case_study_2_COVID19/final_selection", "transcript": "case_study_2_final.html"},
        ],
    },
    {
        "id": "msd",
        "title": "Multiple sulfatase deficiency",
        "kicker": "Library prioritisation",
        "summary": (
            "An ultra-rare disease and a 5,159-compound SPECS library. The agent annotated every "
            "compound from ChEMBL, ranked the library for repurposing potential and assigned "
            "High, Medium or Low confidence tiers."
        ),
        "runs": [
            {"id": "msd", "label": "Full run", "folder": "case_study_3_MSD", "transcript": "case_study_3.html"},
        ],
    },
]


def _files(folder: Path, root: Path) -> List[Dict[str, Any]]:
    if not folder.is_dir():
        return []
    rows = []
    for path in sorted(folder.rglob("*")):
        if path.is_file() and not path.name.startswith("."):
            rows.append(
                {
                    "name": path.name,
                    "path": path.relative_to(root).as_posix(),
                    "size": path.stat().st_size,
                }
            )
    return rows


def catalog() -> List[Dict[str, Any]]:
    '''The case studies with their transcripts and file lists, read from disk.

    Returns:
    ----------
    studies (list): each study with its runs; a run lists the transcript URL and its `input` and `output` files.
    '''

    root = CASE_STUDIES_ROOT
    studies: List[Dict[str, Any]] = []
    for study in CASE_STUDIES:
        runs = []
        for run in study["runs"]:
            folder = root / run["folder"]
            transcript = folder / run["transcript"]
            runs.append(
                {
                    "id": run["id"],
                    "label": run["label"],
                    "transcript": f"{CASE_FILES_PATH}/{transcript.relative_to(root).as_posix()}"
                    if transcript.is_file()
                    else None,
                    "inputs": _files(folder / "input", root),
                    "outputs": _files(folder / "output", root),
                }
            )
        studies.append({**{k: v for k, v in study.items() if k != "runs"}, "runs": runs})
    return studies


ROUTER = APIRouter()


@ROUTER.get("/api/case-studies")
async def list_case_studies() -> List[Dict[str, Any]]:
    return catalog()


def mount_files(application) -> None:
    '''Serve the archive. StaticFiles refuses paths that climb out of the directory.

    Parameters:
    ---------
    application (FastAPI): the app to mount on.
    '''

    if CASE_STUDIES_ROOT.is_dir():
        application.mount(CASE_FILES_PATH, StaticFiles(directory=CASE_STUDIES_ROOT), name="case-files")


__all__ = ["CASE_STUDIES", "ROUTER", "catalog", "mount_files"]
