"""Create plan.pdf, a made-up health plan used by the example and the tests."""
from pathlib import Path

import pymupdf

SECTIONS = [
    ("Riverside Health Plan (fictional)", "This sample document describes an invented plan. It is not a real insurance product."),
    ("Deductible", "The yearly deductible is $750 per person and $1,500 per family. Preventive care is covered before the deductible is met."),
    ("Primary Care and Specialists", "A primary care visit costs $25. A specialist visit costs $60. No referral is needed to see a specialist."),
    ("Emergency Care", "An emergency room visit costs $300. The fee is waived if the member is admitted to the hospital."),
    ("Prescription Drugs", "Generic drugs cost $10 for a 30-day supply. Brand-name drugs cost $45 for a 30-day supply. Specialty drugs need prior authorization."),
    ("Out-of-Network Care", "The plan pays 50% of the allowed amount for out-of-network care. Members pay the other half and any amount above it."),
    ("Exclusions", "The plan does not cover cosmetic surgery, experimental treatments or travel expenses."),
    ("Adding Dependents", "A newborn can be added within 30 days of birth. Other changes are made during open enrollment in November."),
]


def main(path=Path(__file__).with_name("plan.pdf")):
    doc = pymupdf.open()
    page, y = doc.new_page(), 60
    for title, body in SECTIONS:
        page.insert_text((60, y), title, fontsize=16)
        page.insert_textbox(pymupdf.Rect(60, y + 12, 535, y + 70), body, fontsize=11)
        y += 88
    doc.save(path)


if __name__ == "__main__":
    main()
