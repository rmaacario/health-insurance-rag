"""Write true and false statements about the plans, to test the checker without an LLM.

Each false statement changes one value: for the value of another plan, or for another
value of the same plan. The checker was chosen on the first wording only. The second one was
written afterwards and is the fair test.
"""
import json
from pathlib import Path

from make_plans import PLANS

FIRST_WORDING = {
    "person": "On the {plan} plan, each person has a yearly deductible of {value}.",
    "family": "A family on the {plan} plan has a yearly deductible of {value}.",
    "cap": "With {plan}, the most you pay in a year for covered care is {value}.",
    "primary": "Seeing a primary care doctor on the {plan} plan costs {value}.",
    "specialist": "On the {plan} plan, you pay {value} to see a specialist.",
    "er": "The emergency room fee on the {plan} plan is {value}.",
    "urgent": "Urgent care costs {value} per visit on the {plan} plan.",
    "ambulance": "On the {plan} plan, a trip in a ground ambulance costs {value}.",
    "tele": "A video visit costs {value} with the {plan} plan.",
    "generic": "On the {plan} plan, a 30-day supply of a generic drug costs {value}.",
    "brand": "A 30-day supply of a brand-name drug costs {value} on the {plan} plan.",
    "therapy": "Each outpatient therapy session costs {value} on the {plan} plan.",
    "physio": "The {plan} plan covers {value} sessions of physical therapy per year.",
    "maternity": "For the delivery, a {plan} member pays {value} of the hospital cost.",
    "out": "Outside the network, the {plan} plan pays {value} of the allowed amount.",
    "newborn": "You have {value} days after the birth to add a newborn to the {plan} plan.",
    "claims": "On the {plan} plan, you have {value} days after the visit to send a claim.",
    "appeal": "On the {plan} plan, you can appeal a denied claim within {value} days.",
}
SECOND_WORDING = {
    "person": "{plan} members pay the first {value} of their own care each year before the plan starts to pay.",
    "family": "For a whole family, the {plan} deductible is {value} a year.",
    "cap": "{plan} members never pay more than {value} a year for covered care.",
    "primary": "You pay {value} for a primary care visit with the {plan} plan.",
    "specialist": "The {plan} plan charges {value} for each visit to a specialist.",
    "er": "If you go to the emergency room on the {plan} plan, you pay {value}.",
    "urgent": "The price of an urgent care visit under {plan} is {value}.",
    "ambulance": "{plan} members pay {value} for a ground ambulance.",
    "tele": "Talking to a doctor by video costs {value} on {plan}.",
    "generic": "Generic medicine is {value} for 30 days on the {plan} plan.",
    "brand": "Under {plan}, brand-name medicine is {value} for 30 days.",
    "therapy": "{plan} members pay {value} for a therapy session.",
    "physio": "You can have up to {value} physical therapy sessions a year with {plan}.",
    "maternity": "Your share of the hospital cost of a delivery is {value} on the {plan} plan.",
    "out": "If you leave the network, {plan} covers {value} of the allowed amount.",
    "newborn": "Parents on the {plan} plan can add a baby up to {value} days after birth.",
    "claims": "{plan} members must send their claims no later than {value} days after the visit.",
    "appeal": "If {plan} denies a claim, you have {value} days to appeal.",
}
SWAPS = {
    "person": "family", "family": "person", "cap": "family", "primary": "specialist",
    "specialist": "primary", "er": "ambulance", "urgent": "er", "ambulance": "urgent",
    "tele": "primary", "generic": "brand", "brand": "generic", "therapy": "tele",
    "physio": "newborn", "maternity": "out", "out": "maternity", "newborn": "appeal",
    "claims": "appeal", "appeal": "claims",
}


def cases(statements: dict, wording: str):
    names = list(PLANS)
    for i, plan in enumerate(names):
        values, other = PLANS[plan], PLANS[names[(i + 1) % len(names)]]
        for key, statement in statements.items():
            options = {"true": values[key], "other_plan": other[key], "same_plan": values[SWAPS[key]]}
            for kind, value in options.items():
                if kind == "true" or value != values[key]:
                    yield {"text": statement.format(plan=plan, value=value), "kind": kind, "wording": wording}


if __name__ == "__main__":
    with open(Path(__file__).with_name("checker_cases.jsonl"), "w") as f:
        for statements, wording in ((FIRST_WORDING, "first"), (SECOND_WORDING, "second")):
            f.writelines(json.dumps(case) + "\n" for case in cases(statements, wording))
