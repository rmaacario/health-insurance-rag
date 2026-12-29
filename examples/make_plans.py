"""Create three made-up health plans with the same structure and different numbers."""
from pathlib import Path

import pymupdf

PLANS = {
    "Bronze": dict(person="$3,000", family="$6,000", cap="$8,500", primary="$45", specialist="$90", referral="A referral from the primary care doctor is needed to see a specialist.", er="$500", urgent="$95", generic="$20", brand="$80", specialty="50% of the cost", out="40%", physio=20, therapy="$45", maternity="30%", glasses="Adult glasses are not covered.", ambulance="$350", tele="$15", newborn=30, claims=90, appeal=60),
    "Silver": dict(person="$1,500", family="$3,000", cap="$6,000", primary="$30", specialist="$60", referral="No referral is needed to see a specialist.", er="$300", urgent="$60", generic="$10", brand="$45", specialty="30% of the cost", out="50%", physio=30, therapy="$30", maternity="20%", glasses="The plan pays up to $100 a year for adult glasses.", ambulance="$200", tele="$5", newborn=30, claims=120, appeal=90),
    "Gold": dict(person="$500", family="$1,000", cap="$3,500", primary="$15", specialist="$35", referral="No referral is needed to see a specialist.", er="$150", urgent="$35", generic="$5", brand="$25", specialty="20% of the cost", out="70%", physio=45, therapy="$15", maternity="10%", glasses="The plan pays up to $250 a year for adult glasses.", ambulance="$100", tele="$0", newborn=60, claims=180, appeal=120),
}

SECTIONS = [
    ("About This Document", "This sample describes an invented plan. It is not a real insurance product."),
    ("Deductible", "The yearly deductible is {person} per person and {family} per family. Preventive care is covered before the deductible is met."),
    ("Out-of-Pocket Maximum", "A member pays at most {cap} a year for covered care. After that, the plan pays 100% of covered costs until the end of the year."),
    ("Primary Care and Specialists", "A primary care visit costs {primary}. A specialist visit costs {specialist}. {referral}"),
    ("Emergency Care", "An emergency room visit costs {er}. The fee is waived if the member is admitted to the hospital."),
    ("Urgent Care and Ambulance", "An urgent care visit costs {urgent}. A ground ambulance trip costs {ambulance}."),
    ("Telehealth", "A video visit with a doctor costs {tele}. Video visits are available every day of the week."),
    ("Prescription Drugs", "Generic drugs cost {generic} for a 30-day supply. Brand-name drugs cost {brand} for a 30-day supply. For specialty drugs, the member pays {specialty} and needs prior authorization."),
    ("Mental Health", "An outpatient therapy session costs {therapy}. There is no yearly limit on the number of sessions."),
    ("Physical Therapy", "The plan covers up to {physio} physical therapy sessions a year. More sessions need prior authorization."),
    ("Maternity", "Prenatal visits are covered in full. For the delivery, the member pays {maternity} of the hospital cost after the deductible."),
    ("Vision", "One eye exam a year is covered in full. {glasses}"),
    ("Out-of-Network Care", "The plan pays {out} of the allowed amount for out-of-network care. Members pay the rest and any amount above it."),
    ("Exclusions", "The plan does not cover cosmetic surgery, experimental treatments or travel expenses."),
    ("Adding Dependents", "A newborn can be added within {newborn} days of birth. Other changes are made during open enrollment in November."),
    ("Claims and Appeals", "Claims must be sent within {claims} days of the visit. A member can appeal a denied claim within {appeal} days of the decision."),
]


def make_plan(name: str, folder: Path) -> Path:
    doc = pymupdf.open()
    page, y = doc.new_page(), 60
    page.insert_text((60, y), f"Riverside {name} Plan (fictional)", fontsize=20)
    y += 50
    for title, body in SECTIONS:
        if y > 700:
            page, y = doc.new_page(), 60
        page.insert_text((60, y), title, fontsize=15)
        page.insert_textbox(pymupdf.Rect(60, y + 10, 535, y + 75), body.format(**PLANS[name]), fontsize=11)
        y += 95
    path = folder / f"{name.lower()}.pdf"
    doc.save(path)
    return path


if __name__ == "__main__":
    for plan in PLANS:
        print(make_plan(plan, Path(__file__).parent))
