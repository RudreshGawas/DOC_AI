"""Deterministic synthetic healthcare administration PDF & ground-truth generator.

Generates 45 synthetic PDFs across 3 document categories (referral, insurance, authorization)
and 7 dataset scenarios (complete, missing_fields, conflicting_values, different_layouts,
duplicate, ambiguous_text, scanned_style), plus independent ground-truth JSON annotations
and a 60-question QA evaluation benchmark.
"""

from __future__ import annotations

import hashlib
import io
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFilter, ImageFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.logging_config import get_logger
from src.schemas import (
    DatasetScenario,
    DocumentType,
    ExtractedField,
    GroundTruthDocument,
    ManifestEntry,
    QABenchmarkItem,
)

logger = get_logger("dataset.generator")


@dataclass(frozen=True)
class PatientSeed:
    patient_id: str
    patient_name: str
    date_of_birth: str
    insurance_id: str
    referring_doctor: str
    requested_procedure: str
    insurer_name: str
    auth_code: str
    facility: str
    clinical_note: str


PATIENT_SEEDS: list[PatientSeed] = [
    PatientSeed(
        patient_id="PAT-001",
        patient_name="Aarav Shah",
        date_of_birth="1984-03-14",
        insurance_id="INS-73137",
        referring_doctor="Dr. Priya Nair",
        requested_procedure="MRI Lumbar Spine without Contrast",
        insurer_name="BlueHorizon Health Plan",
        auth_code="AUTH-90412",
        facility="Metro Imaging & Diagnostics",
        clinical_note="Persistent lower back pain radiating to left leg for 8 weeks despite physical therapy.",
    ),
    PatientSeed(
        patient_id="PAT-002",
        patient_name="Elena Rostova",
        date_of_birth="1976-11-02",
        insurance_id="INS-48291",
        referring_doctor="Dr. Marcus Vance",
        requested_procedure="CT Coronary Angiography",
        insurer_name="Aegis Care Mutual",
        auth_code="AUTH-33189",
        facility="Heartland Cardiac Center",
        clinical_note="Exertional chest tightness with borderline stress ECG findings.",
    ),
    PatientSeed(
        patient_id="PAT-003",
        patient_name="Liam O'Connor",
        date_of_birth="1991-07-23",
        insurance_id="INS-61904",
        referring_doctor="Dr. Hannah Kim",
        requested_procedure="Arthroscopic Right Knee Meniscectomy",
        insurer_name="Summit National Insurance",
        auth_code="AUTH-55210",
        facility="OrthoCare Surgical Pavilion",
        clinical_note="Confirmed medial meniscus tear on prior ultrasound; mechanical locking.",
    ),
    PatientSeed(
        patient_id="PAT-004",
        patient_name="Sofia Morales",
        date_of_birth="1969-01-19",
        insurance_id="INS-88412",
        referring_doctor="Dr. David Chen",
        requested_procedure="Upper GI Endoscopy (EGD)",
        insurer_name="ClearPath Health",
        auth_code="AUTH-71204",
        facility="Valley Digestive Clinic",
        clinical_note="Chronic refractory reflux and dysphagia symptoms over 4 months.",
    ),
    PatientSeed(
        patient_id="PAT-005",
        patient_name="Noah Takahashi",
        date_of_birth="1988-09-30",
        insurance_id="INS-29540",
        referring_doctor="Dr. Rachel Green",
        requested_procedure="Polysomnography Sleep Study",
        insurer_name="Pacific Meridian Health",
        auth_code="AUTH-66321",
        facility="Cascade Sleep Institute",
        clinical_note="Witnessed apneas, daytime hypersomnolence, Epworth score 15.",
    ),
    PatientSeed(
        patient_id="PAT-006",
        patient_name="Maya Patel",
        date_of_birth="1995-05-08",
        insurance_id="INS-50718",
        referring_doctor="Dr. Omar Farooq",
        requested_procedure="MRI Brain with and without Contrast",
        insurer_name="UnitedCare Alliance",
        auth_code="AUTH-84905",
        facility="NeuroScience Imaging Hub",
        clinical_note="New-onset unilateral migraine aura and visual field disturbance.",
    ),
    PatientSeed(
        patient_id="PAT-007",
        patient_name="Daniel Brooks",
        date_of_birth="1972-12-11",
        insurance_id="INS-19384",
        referring_doctor="Dr. Susan Alvarez",
        requested_procedure="PET-CT Whole Body Scan",
        insurer_name="Evergreen Health Trust",
        auth_code="AUTH-40128",
        facility="Oncology Diagnostics West",
        clinical_note="Staging evaluation following biopsy-confirmed pulmonary nodule.",
    ),
    PatientSeed(
        patient_id="PAT-008",
        patient_name="Chloe Bernard",
        date_of_birth="1980-06-27",
        insurance_id="INS-64023",
        referring_doctor="Dr. Kenneth Wu",
        requested_procedure="Physical Therapy Outpatient 12 Visits",
        insurer_name="BlueHorizon Health Plan",
        auth_code="AUTH-21977",
        facility="ActiveMotion Rehab Center",
        clinical_note="Post-rotator cuff repair rehabilitation phase II.",
    ),
    PatientSeed(
        patient_id="PAT-009",
        patient_name="Victor Mensah",
        date_of_birth="1964-04-05",
        insurance_id="INS-77451",
        referring_doctor="Dr. Angela Foster",
        requested_procedure="Cardiac Echocardiogram Transthoracic",
        insurer_name="Aegis Care Mutual",
        auth_code="AUTH-98311",
        facility="Heartland Cardiac Center",
        clinical_note="Systolic murmur evaluation and hypertension follow-up.",
    ),
    PatientSeed(
        patient_id="PAT-010",
        patient_name="Grace Lindqvist",
        date_of_birth="1993-08-16",
        insurance_id="INS-35609",
        referring_doctor="Dr. Benjamin Scott",
        requested_procedure="CT Sinus without Contrast",
        insurer_name="ClearPath Health",
        auth_code="AUTH-14782",
        facility="Northside ENT & Imaging",
        clinical_note="Recurrent chronic rhinosinusitis unresponsive to medical therapy.",
    ),
    PatientSeed(
        patient_id="PAT-011",
        patient_name="Tariq Al-Mansoor",
        date_of_birth="1979-02-22",
        insurance_id="INS-91205",
        referring_doctor="Dr. Laura Bennett",
        requested_procedure="Epidural Steroid Injection L4-L5",
        insurer_name="Summit National Insurance",
        auth_code="AUTH-50839",
        facility="Spine & Pain Relief Center",
        clinical_note="Lumbar radiculopathy confirmed on prior MRI.",
    ),
    PatientSeed(
        patient_id="PAT-012",
        patient_name="Hannah Kowalski",
        date_of_birth="1986-10-09",
        insurance_id="INS-44817",
        referring_doctor="Dr. Samuel Park",
        requested_procedure="DEXA Bone Density Scan",
        insurer_name="Pacific Meridian Health",
        auth_code="AUTH-62410",
        facility="Women's Preventive Diagnostics",
        clinical_note="Long-term corticosteroid therapy osteoporosis screening.",
    ),
    PatientSeed(
        patient_id="PAT-013",
        patient_name="Lucas Ferreira",
        date_of_birth="1975-07-04",
        insurance_id="INS-53920",
        referring_doctor="Dr. Emily Stone",
        requested_procedure="EMG Nerve Conduction Study",
        insurer_name="UnitedCare Alliance",
        auth_code="AUTH-77532",
        facility="Metro Neurology Associates",
        clinical_note="Progressive bilateral hand paresthesia.",
    ),
    PatientSeed(
        patient_id="PAT-014",
        patient_name="Nadia Volkov",
        date_of_birth="1990-01-28",
        insurance_id="INS-80164",
        referring_doctor="Dr. Gregory Adams",
        requested_procedure="MRI Right Shoulder without Contrast",
        insurer_name="Evergreen Health Trust",
        auth_code="AUTH-39401",
        facility="OrthoCare Surgical Pavilion",
        clinical_note="Suspected labral tear after athletic injury.",
    ),
    PatientSeed(
        patient_id="PAT-015",
        patient_name="Ethan Goldberg",
        date_of_birth="1967-09-12",
        insurance_id="INS-26783",
        referring_doctor="Dr. Monica Bell",
        requested_procedure="Colonoscopy Diagnostic Screening",
        insurer_name="BlueHorizon Health Plan",
        auth_code="AUTH-81056",
        facility="Valley Digestive Clinic",
        clinical_note="Positive fecal immunochemical test requiring diagnostic follow-up.",
    ),
]


def _scenario_for_patient(idx: int, doc_type: DocumentType) -> tuple[DatasetScenario, str]:
    """Assign deterministic scenario and layout variant per patient index (0-based)."""
    if idx < 6:
        return "complete", "standard"
    if idx in (6, 7):
        return "missing_fields", "standard"
    if idx in (8, 9):
        return "conflicting_values", "standard"
    if idx in (10, 11):
        return "different_layouts", "tabular_multipage"
    if idx == 12:
        return ("duplicate", "standard") if doc_type == "referral" else ("complete", "standard")
    if idx == 13:
        return "ambiguous_text", "narrative"
    return "scanned_style", "scanned_image"


def _render_reportlab_pdf(
    output_path: Path,
    title: str,
    header_lines: list[str],
    body_sections: list[tuple[str, list[str]]],
    table_rows: list[list[str]] | None = None,
    multipage: bool = False,
) -> int:
    """Render a crisp synthetic PDF using ReportLab and return page count."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Heading1"],
        fontSize=15,
        textColor=colors.HexColor("#123456"),
        spaceAfter=8,
    )
    section_style = ParagraphStyle(
        "SectionHead",
        parent=styles["Heading2"],
        fontSize=11,
        textColor=colors.HexColor("#1F4E78"),
        spaceBefore=8,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "BodyTextCustom",
        parent=styles["Normal"],
        fontSize=10,
        leading=14,
        spaceAfter=3,
    )

    story: list[Any] = [Paragraph(title, title_style)]
    for line in header_lines:
        story.append(Paragraph(line, body_style))
    story.append(Spacer(1, 0.15 * inch))

    if table_rows:
        tbl = Table(table_rows, colWidths=[2.1 * inch, 4.4 * inch])
        tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EEF3F8")),
                    ("TEXTCOLOR", (0, 0), (-1, -1), colors.black),
                    ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 9.5),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#C8D2DC")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(tbl)
        story.append(Spacer(1, 0.15 * inch))

    for idx, (heading, lines) in enumerate(body_sections):
        if multipage and idx == 1:
            story.append(PageBreak())
        story.append(Paragraph(heading, section_style))
        for line in lines:
            story.append(Paragraph(line, body_style))

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=LETTER,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch,
    )
    doc.build(story)
    return 2 if multipage and len(body_sections) > 1 else 1


def _render_scanned_pdf(output_path: Path, title: str, lines: list[str], seed: int) -> int:
    """Render a scanned-style image-only PDF (no selectable text stream) for OCR testing."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    width, height = 1240, 1600
    img = Image.new("RGB", (width, height), color=(248, 246, 240))
    draw = ImageDraw.Draw(img)

    try:
        title_font = ImageFont.truetype("arial.ttf", 34)
        body_font = ImageFont.truetype("arial.ttf", 24)
    except OSError:
        title_font = ImageFont.load_default()
        body_font = ImageFont.load_default()

    draw.rectangle([(60, 60), (width - 60, height - 60)], outline=(140, 140, 140), width=3)
    draw.text((90, 95), title, fill=(20, 40, 70), font=title_font)
    draw.line([(90, 145), (width - 90, 145)], fill=(120, 120, 120), width=2)

    y = 185
    for line in lines:
        draw.text((95, y), line, fill=(30, 30, 30), font=body_font)
        y += 46

    rng = random.Random(seed)
    for _ in range(350):
        px = rng.randint(0, width - 1)
        py = rng.randint(0, height - 1)
        shade = rng.randint(180, 225)
        draw.point((px, py), fill=(shade, shade, shade))

    img = img.rotate(rng.uniform(-0.6, 0.6), fillcolor=(248, 246, 240))
    img = img.filter(ImageFilter.GaussianBlur(radius=0.35))

    buf = io.BytesIO()
    img.save(buf, format="PDF", resolution=150.0)
    output_path.write_bytes(buf.getvalue())
    return 1


def _build_doc_content_and_gt(
    doc_id: str,
    seed: PatientSeed,
    doc_type: DocumentType,
    scenario: DatasetScenario,
    layout_variant: str,
    duplicate_of: str | None = None,
) -> tuple[str, list[str], list[tuple[str, list[str]]], list[list[str]] | None, dict[str, ExtractedField]]:
    """Build exact deterministic text lines and independent ground-truth ExtractedField records."""
    dob_value = seed.date_of_birth
    ins_value = seed.insurance_id
    doc_value = seed.referring_doctor
    proc_value = seed.requested_procedure

    # Apply scenario perturbations deterministically
    fields: dict[str, ExtractedField] = {}

    if scenario == "missing_fields":
        if doc_type == "referral":
            ins_value = None  # type: ignore[assignment]
        elif doc_type == "insurance":
            doc_value = None  # type: ignore[assignment]
        elif doc_type == "authorization":
            proc_value = None  # type: ignore[assignment]

    if scenario == "conflicting_values":
        # Deliberate cross-document conflict: insurance & authorization carry a mismatched DOB/Insurance ID
        if doc_type == "insurance":
            parts = dob_value.split("-")
            dob_value = f"{parts[0]}-{parts[1]}-{int(parts[2]) + 1:02d}"
        elif doc_type == "authorization":
            ins_value = f"{seed.insurance_id}-ALT"

    # Build text lines and page placements
    doc_titles = {
        "referral": "OUTPATIENT SPECIALIST REFERRAL LETTER",
        "insurance": "PATIENT INSURANCE VERIFICATION RECORD",
        "authorization": "PRIOR AUTHORIZATION DETERMINATION FORM",
    }
    title = doc_titles[doc_type]

    line_patient = f"Patient Name: {seed.patient_name}"
    line_dob = f"Date of Birth: {dob_value}" if dob_value else "Date of Birth: [Not Provided]"
    line_ins = f"Insurance ID: {ins_value}" if ins_value else "Insurance ID: [Pending Verification]"
    line_doc = f"Referring Doctor: {doc_value}" if doc_value else "Referring Doctor: [Not Listed]"
    line_proc = f"Requested Procedure: {proc_value}" if proc_value else "Requested Procedure: [To Be Determined]"

    if scenario == "ambiguous_text":
        line_dob = f"Date of Birth: {seed.date_of_birth} (unverified; intake note also lists {seed.date_of_birth[:-2]}01)"
        line_proc = f"Requested Procedure: {seed.requested_procedure} or alternative diagnostic CT pending specialist review"

    header_lines = [
        f"Document ID: {doc_id} | Patient ID: {seed.patient_id} | Facility: {seed.facility}",
        f"Insurance Carrier: {seed.insurer_name} | Authorization Reference: {seed.auth_code}",
    ]

    multipage = layout_variant == "tabular_multipage"
    table_rows: list[list[str]] | None = None

    if layout_variant == "tabular_multipage":
        table_rows = [
            ["Field", "Recorded Value"],
            ["Patient Name", seed.patient_name],
            ["Date of Birth", dob_value or "[Not Provided]"],
            ["Insurance ID", ins_value or "[Pending Verification]"],
        ]
        # Page 1 has Patient Name, DOB, Insurance ID; Page 2 has Referring Doctor & Requested Procedure
        body_sections = [
            (
                "Administrative Coverage Summary",
                [
                    f"Plan Sponsor: {seed.insurer_name}",
                    f"Authorization Number: {seed.auth_code}",
                    f"Servicing Facility: {seed.facility}",
                ],
            ),
            (
                "Clinical Order & Referral Details",
                [
                    line_doc,
                    line_proc,
                    f"Clinical Rationale: {seed.clinical_note}",
                    "Attestation: Administrative record generated for healthcare workflow verification.",
                ],
            ),
        ]
    else:
        body_sections = [
            (
                "Patient & Coverage Identification",
                [
                    line_patient,
                    line_dob,
                    line_ins,
                ],
            ),
            (
                "Order & Clinical Justification",
                [
                    line_doc,
                    line_proc,
                    f"Clinical Summary: {seed.clinical_note}",
                    f"Servicing Center: {seed.facility}",
                ],
            ),
        ]

    # Ground truth assignment directly from source data (never from LLM output)
    page_p1 = 1
    page_p2 = 2 if multipage else 1

    fields["patient_name"] = ExtractedField(
        state="present",
        value=seed.patient_name,
        evidence=f"Patient Name: {seed.patient_name}" if not multipage else seed.patient_name,
        page_number=page_p1,
    )

    if scenario == "ambiguous_text":
        fields["date_of_birth"] = ExtractedField(
            state="ambiguous",
            value=None,
            evidence=line_dob,
            page_number=page_p1,
        )
        fields["requested_procedure"] = ExtractedField(
            state="ambiguous",
            value=None,
            evidence=line_proc,
            page_number=page_p2,
        )
    else:
        fields["date_of_birth"] = (
            ExtractedField(
                state="present",
                value=dob_value,
                evidence=line_dob if not multipage else dob_value,
                page_number=page_p1,
            )
            if dob_value
            else ExtractedField(state="absent", value=None, evidence=None, page_number=None)
        )
        fields["requested_procedure"] = (
            ExtractedField(
                state="present",
                value=proc_value,
                evidence=line_proc,
                page_number=page_p2,
            )
            if proc_value
            else ExtractedField(state="absent", value=None, evidence=None, page_number=None)
        )

    fields["insurance_id"] = (
        ExtractedField(
            state="present",
            value=ins_value,
            evidence=line_ins if not multipage else ins_value,
            page_number=page_p1,
        )
        if ins_value
        else ExtractedField(state="absent", value=None, evidence=None, page_number=None)
    )

    fields["referring_doctor"] = (
        ExtractedField(
            state="present",
            value=doc_value,
            evidence=line_doc,
            page_number=page_p2,
        )
        if doc_value
        else ExtractedField(state="absent", value=None, evidence=None, page_number=None)
    )

    return title, header_lines, body_sections, table_rows, fields


def _build_qa_benchmark(
    gt_docs: list[GroundTruthDocument],
) -> list[QABenchmarkItem]:
    """Generate 60 deterministic QA benchmark pairs covering all 6 question categories."""
    qa_items: list[QABenchmarkItem] = []
    by_patient: dict[str, list[GroundTruthDocument]] = {}
    for doc in gt_docs:
        by_patient.setdefault(doc.patient_id, []).append(doc)

    counter = 1

    def add_qa(
        question: str,
        expected: str,
        patient_id: str | None,
        rel_docs: list[str],
        category: str,
        is_answerable: bool = True,
    ) -> None:
        nonlocal counter
        qa_items.append(
            QABenchmarkItem(
                qa_id=f"QA-{counter:03d}",
                question=question,
                expected_answer=expected,
                patient_id=patient_id,
                relevant_document_ids=rel_docs,
                relevant_chunk_ids=[],
                category=category,  # type: ignore[arg-type]
                is_answerable=is_answerable,
            )
        )
        counter += 1

    # 1. Exact lookup (15 questions: insurance ID & auth/DOB)
    for seed in PATIENT_SEEDS[:8]:
        docs = by_patient[seed.patient_id]
        ins_docs = [d.document_id for d in docs if d.fields["insurance_id"].state == "present"]
        if ins_docs and docs[0].scenario != "conflicting_values":
            add_qa(
                f"What is {seed.patient_name}'s insurance ID?",
                seed.insurance_id,
                seed.patient_id,
                ins_docs,
                "exact_lookup",
            )
        ref_docs = [d.document_id for d in docs if d.fields["referring_doctor"].state == "present"]
        if ref_docs:
            add_qa(
                f"Which doctor referred {seed.patient_name}?",
                seed.referring_doctor,
                seed.patient_id,
                ref_docs,
                "exact_lookup",
            )

    # 2. Semantic lookup (12 questions: procedures and clinical rationale)
    for seed in PATIENT_SEEDS[:12]:
        docs = by_patient[seed.patient_id]
        proc_docs = [d.document_id for d in docs if d.fields["requested_procedure"].state == "present"]
        if proc_docs:
            add_qa(
                f"What procedure or treatment was requested for {seed.patient_name}?",
                seed.requested_procedure,
                seed.patient_id,
                proc_docs,
                "semantic_lookup",
            )

    # 3. Cross-document reasoning (12 questions: facility, insurer, consistency across docs)
    for seed in PATIENT_SEEDS[:6]:
        docs = by_patient[seed.patient_id]
        all_ids = [d.document_id for d in docs]
        add_qa(
            f"Is {seed.patient_name}'s date of birth consistent across all documents?",
            f"Yes, the date of birth {seed.date_of_birth} is consistent across documents.",
            seed.patient_id,
            all_ids,
            "cross_document_reasoning",
        )
        add_qa(
            f"Which facility and insurance carrier are associated with {seed.patient_name}'s care?",
            f"{seed.facility} and {seed.insurer_name}",
            seed.patient_id,
            all_ids,
            "cross_document_reasoning",
        )

    # 4. Missing information (6 questions)
    for seed in PATIENT_SEEDS[6:8]:
        docs = by_patient[seed.patient_id]
        ref_doc = next(d for d in docs if d.document_type == "referral")
        ins_doc = next(d for d in docs if d.document_type == "insurance")
        auth_doc = next(d for d in docs if d.document_type == "authorization")
        add_qa(
            f"What is the insurance ID listed in referral document {ref_doc.document_id} for {seed.patient_name}?",
            "Insufficient evidence: Insurance ID is not provided in this document.",
            seed.patient_id,
            [ref_doc.document_id],
            "missing_information",
            is_answerable=False,
        )
        add_qa(
            f"Which referring doctor is listed in insurance document {ins_doc.document_id} for {seed.patient_name}?",
            "Insufficient evidence: Referring doctor is not listed in this document.",
            seed.patient_id,
            [ins_doc.document_id],
            "missing_information",
            is_answerable=False,
        )
        add_qa(
            f"What procedure is listed in authorization document {auth_doc.document_id} for {seed.patient_name}?",
            "Insufficient evidence: Requested procedure is not specified in this document.",
            seed.patient_id,
            [auth_doc.document_id],
            "missing_information",
            is_answerable=False,
        )

    # 5. Conflicting information (6 questions)
    for seed in PATIENT_SEEDS[8:10]:
        docs = by_patient[seed.patient_id]
        all_ids = [d.document_id for d in docs]
        add_qa(
            f"Is {seed.patient_name}'s date of birth consistent across documents?",
            f"Conflict detected in date of birth across documents for {seed.patient_name}.",
            seed.patient_id,
            all_ids,
            "conflicting_information",
        )
        add_qa(
            f"Are there any conflicting identifiers across {seed.patient_name}'s records?",
            f"Yes, conflicting values exist for date_of_birth and insurance_id across {seed.patient_name}'s documents.",
            seed.patient_id,
            all_ids,
            "conflicting_information",
        )
        add_qa(
            f"Does {seed.patient_name}'s authorization form match the referral insurance ID?",
            f"No, the authorization form contains a conflicting insurance ID ({seed.insurance_id}-ALT vs {seed.insurance_id}).",
            seed.patient_id,
            all_ids,
            "conflicting_information",
        )

    # 6. Unanswerable (9 questions)
    unanswerable_prompts = [
        ("PAT-001", "What is Aarav Shah's blood pressure reading from his last physical?"),
        ("PAT-002", "What is Elena Rostova's home street address and phone number?"),
        ("PAT-003", "What prescription dosage of ibuprofen was Liam O'Connor given?"),
        ("PAT-004", "How much is Sofia Morales's annual insurance deductible in dollars?"),
        ("PAT-005", "What is Noah Takahashi's employer name?"),
        ("PAT-006", "What allergy medications is Maya Patel currently taking?"),
        ("PAT-011", "What is Tariq Al-Mansoor's surgical copay percentage?"),
        ("PAT-012", "When was Hannah Kowalski's previous bone density scan performed?"),
        (None, "What is the hospital's annual revenue for 2025?"),
    ]
    for pid, prompt in unanswerable_prompts:
        rel = [d.document_id for d in by_patient[pid]] if pid else []
        add_qa(
            prompt,
            "Insufficient evidence in the provided documents to answer this question.",
            pid,
            rel,
            "unanswerable",
            is_answerable=False,
        )

    return qa_items


def generate_synthetic_dataset(data_dir: Path | str = Path("data")) -> dict[str, Any]:
    """Generate the full 45-PDF synthetic dataset, ground truth, manifest, and QA benchmark."""
    data_path = Path(data_dir)
    pdfs_dir = data_path / "pdfs"
    gt_dir = data_path / "ground_truth"
    pdfs_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    manifest: list[ManifestEntry] = []
    gt_docs: list[GroundTruthDocument] = []
    doc_counter = 1
    doc_types: list[DocumentType] = ["referral", "insurance", "authorization"]

    first_referral_id: str | None = None

    for p_idx, seed in enumerate(PATIENT_SEEDS):
        for dtype in doc_types:
            doc_id = f"DOC-{doc_counter:03d}"
            doc_counter += 1

            scenario, layout = _scenario_for_patient(p_idx, dtype)
            duplicate_of: str | None = None
            target_seed = seed

            if scenario == "duplicate":
                # Duplicate of PAT-001's referral letter content with a new DOC ID
                target_seed = PATIENT_SEEDS[0]
                duplicate_of = first_referral_id

            if p_idx == 0 and dtype == "referral":
                first_referral_id = doc_id

            filename = f"{doc_id}_{dtype}_{target_seed.patient_id}.pdf"
            pdf_path = pdfs_dir / filename
            gt_path = gt_dir / f"{doc_id}.json"

            title, header_lines, body_sections, table_rows, fields = _build_doc_content_and_gt(
                doc_id=doc_id,
                seed=target_seed,
                doc_type=dtype,
                scenario=scenario,
                layout_variant=layout,
                duplicate_of=duplicate_of,
            )

            if scenario == "scanned_style":
                flat_lines = list(header_lines)
                for sec_head, sec_lines in body_sections:
                    flat_lines.append(f"--- {sec_head} ---")
                    flat_lines.extend(sec_lines)
                seed_int = int(hashlib.md5(doc_id.encode()).hexdigest()[:8], 16)
                page_count = _render_scanned_pdf(pdf_path, title, flat_lines, seed=seed_int)
            else:
                page_count = _render_reportlab_pdf(
                    output_path=pdf_path,
                    title=title,
                    header_lines=header_lines,
                    body_sections=body_sections,
                    table_rows=table_rows,
                    multipage=(layout == "tabular_multipage"),
                )

            gt_doc = GroundTruthDocument(
                document_id=doc_id,
                patient_id=target_seed.patient_id,
                document_type=dtype,
                scenario=scenario,
                filename=filename,
                layout_variant=layout,
                duplicate_of=duplicate_of,
                fields=fields,
            )
            gt_path.write_text(gt_doc.model_dump_json(indent=2), encoding="utf-8")
            gt_docs.append(gt_doc)

            manifest.append(
                ManifestEntry(
                    document_id=doc_id,
                    patient_id=target_seed.patient_id,
                    document_type=dtype,
                    scenario=scenario,
                    filename=filename,
                    pdf_path=str(pdf_path.as_posix()),
                    ground_truth_path=str(gt_path.as_posix()),
                    layout_variant=layout,
                    page_count=page_count,
                    duplicate_of=duplicate_of,
                )
            )

    manifest_path = data_path / "manifest.json"
    manifest_path.write_text(
        json.dumps([m.model_dump() for m in manifest], indent=2),
        encoding="utf-8",
    )

    qa_items = _build_qa_benchmark(gt_docs)
    qa_path = gt_dir / "qa_benchmark.json"
    qa_path.write_text(
        json.dumps([q.model_dump() for q in qa_items], indent=2),
        encoding="utf-8",
    )

    summary = {
        "total_documents": len(manifest),
        "total_qa_pairs": len(qa_items),
        "manifest_path": str(manifest_path),
        "qa_benchmark_path": str(qa_path),
        "scenarios": sorted({m.scenario for m in manifest}),
    }
    logger.info("Generated synthetic dataset: %s", summary)
    return summary


if __name__ == "__main__":
    result = generate_synthetic_dataset()
    print(json.dumps(result, indent=2))
