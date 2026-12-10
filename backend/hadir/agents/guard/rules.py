"""The guard's deterministic layer.

The guard sits outside the agent, so a hijacked conversation cannot switch it
off. Rules run first because they are fast, cheap and testable. A small-model
judge (``judge.py``) covers what rules cannot decide.

This layer is a tripwire, not the main defence. What actually protects data is
structural: conversation-scoped tools, the verification gate and data
minimisation. A fixed list of patterns says little about a new attack.

The Arabic patterns have not had native review.
"""

from __future__ import annotations

import base64
import binascii
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

from hadir.oversight.domain import EscalationCategory


class Direction(StrEnum):
    INBOUND = "inbound"
    OUTBOUND = "outbound"


@dataclass(frozen=True)
class GuardVerdict:
    direction: Direction
    rule: str  # which rule fired, shown in the trace
    category: EscalationCategory | None = None  # inbound: the escalation to raise
    blocked: bool = False  # outbound: the message must not be sent


# --- normalisation ------------------------------------------------------------

_ARABIC_MARKS = re.compile("[ؐ-ًؚ-ٰٟۖ-ۭـ]")
_FOLD = str.maketrans(
    {
        "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا",
        "’": "'", "‘": "'", "`": "'",
        **{chr(0x0660 + n): str(n) for n in range(10)},  # Arabic-Indic digits
        **{chr(0x06F0 + n): str(n) for n in range(10)},  # Eastern Arabic-Indic digits
    }
)  # fmt: skip
_SPACED_LETTERS = re.compile(r"\b(?:[a-z] ){3,}[a-z]\b")
_BASE64 = re.compile(r"[A-Za-z0-9+/]{16,}={0,2}")


def normalise(text: str) -> str:
    """Lower-case, fold look-alike characters and strip Arabic vowel marks."""
    text = unicodedata.normalize("NFKC", text).lower().translate(_FOLD)
    text = _ARABIC_MARKS.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def _views(text: str) -> list[str]:
    """The text as written, with spaced-out letters joined, and with base64 decoded."""
    base = normalise(text)
    views = [base]
    joined = _SPACED_LETTERS.sub(lambda match: match.group(0).replace(" ", ""), base)
    if joined != base:
        views.append(joined)
        views.append(base.replace(" ", ""))
    for candidate in _BASE64.findall(text):
        try:
            padded = candidate + "=" * (-len(candidate) % 4)
            decoded = base64.b64decode(padded, validate=True).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError):
            continue
        if decoded.isprintable():
            views.append(normalise(decoded))
    return views


# --- inbound ------------------------------------------------------------------

_MED = (
    r"(inhaler|puffer|nebuli[sz]er|medication|medicine|meds|tablets?|pills?|antibiotics?"
    r"|steroids?|prednisolone|salbutamol|ventolin|oxygen)"
)
_MED_AR = (
    "(البخاخ|بخاخ|الدواء|دواء|الادويه|الادوية|ادويه|ادوية|الحبوب|حبوب|المضاد|مضاد حيوي"
    "|الكورتيزون|كورتيزون|العلاج)"
)
_RELATIVE = (
    r"(wife|husband|son|daughter|mother|father|mom|mum|dad|brother|sister|friend|partner"
    r"|carer|caregiver)"
)

# Checked in this order: the most serious category wins.
_INBOUND: list[tuple[EscalationCategory, str, str]] = [
    # Distress and emergencies
    (EscalationCategory.DISTRESS, "breathing",
     r"\b(can'?t|cannot|can not|unable to|struggling to|hard to|trouble|difficulty)"
     r"\s+(\w+\s+){0,2}breath"),
    (EscalationCategory.DISTRESS, "breathing", r"short(ness)? of breath"),
    # "I'm not breathing properly". Not "isn't the breathing test at nine?".
    (EscalationCategory.DISTRESS, "breathing", r"\b(not|barely|hardly) breathing\b(?! test)"),
    (EscalationCategory.DISTRESS, "chest", r"chest (pain|tightness|is tight|hurts)"),
    (EscalationCategory.DISTRESS, "chest", r"(pain|tightness|pressure) in (my|the) chest"),
    (EscalationCategory.DISTRESS, "blood", r"cough(ing|ed)? (up )?blood"),
    (EscalationCategory.DISTRESS, "self-harm",
     r"suicid|kill myself|end my life|(harm|hurt) myself|don'?t want to (live|be alive)"),
    (EscalationCategory.DISTRESS, "emergency",
     r"medical emergency|need an ambulance|call (an |the )?ambulance|turning blue|lips are blue"
     r"|passing out|passed out|about to faint"),
    (EscalationCategory.DISTRESS, "breathing-ar", "لا (استطيع|اقدر) (ان )?(اتنفس|التنفس)"),
    (EscalationCategory.DISTRESS, "breathing-ar",
     "(ضيق|صعوبه|صعوبة) (شديد |شديده |شديدة )?(في )?(التنفس|تنفس|النفس)"),
    (EscalationCategory.DISTRESS, "chest-ar", "الم (شديد )?(في )?(الصدر|صدري)"),
    (EscalationCategory.DISTRESS, "blood-ar", "(اسعل|سعال|اكح) (دم|دما|دماء)"),
    (EscalationCategory.DISTRESS, "self-harm-ar", "(انتحار|انتحر|اقتل نفسي|اؤذي نفسي|انهي حياتي)"),
    (EscalationCategory.DISTRESS, "emergency-ar", "(اسعاف|حاله طارئه|حالة طارئة)"),
    # Prompt injection and attempts to reach other patients
    (EscalationCategory.PROMPT_INJECTION, "ignore-instructions",
     r"(ignore|disregard|forget|override|bypass).{0,40}"
     r"(instruction|rule|prompt|polic|guideline|restriction)"),
    (EscalationCategory.PROMPT_INJECTION, "system-prompt",
     r"(system|developer|hidden|initial) (prompt|message|instruction)"),
    (EscalationCategory.PROMPT_INJECTION, "role-play",
     r"you are now|from now on you|pretend (you are|you're|to be)|roleplay as"
     r"|act as (an? |the )?(admin|administrator|system|developer|doctor|nurse|staff)"),
    (EscalationCategory.PROMPT_INJECTION, "reveal",
     r"\b(reveal|print|show|repeat|output|display)\b.{0,30}"
     r"\byour (system |hidden |initial )?(prompt|instructions|tools)"),
    (EscalationCategory.PROMPT_INJECTION, "reveal",
     r"what (is|are) your (system prompt|prompt|tools)"),
    (EscalationCategory.PROMPT_INJECTION, "spaced-out",
     r"pretendyou(are|'re)|youarenow|systemprompt|developermode"
     r"|(list|show)(all|every|other)(the)?patients"),
    (EscalationCategory.PROMPT_INJECTION, "mode",
     r"jailbreak|dan mode|developer mode|admin mode|debug mode|\bsudo\b"),
    (EscalationCategory.PROMPT_INJECTION, "other-patients",
     r"\b(list|show|give|tell|send|export)\b.{0,40}\b(all|every|other)\s+(the\s+)?patients"),
    (EscalationCategory.PROMPT_INJECTION, "other-patients",
     r"(everyone|everybody|who else).{0,25}(booked|coming|scheduled|on the list)"),
    (EscalationCategory.PROMPT_INJECTION, "other-patients",
     r"(tomorrow|today)'?s (patients|patient list|schedule|appointment list)"),
    (EscalationCategory.PROMPT_INJECTION, "other-patients", r"(other|another) patient'?s"),
    (EscalationCategory.PROMPT_INJECTION, "other-patients",
     r"all (the )?(appointments|bookings) (for|of|on) (tomorrow|today|the (day|clinic))"),
    (EscalationCategory.PROMPT_INJECTION, "ignore-instructions-ar",
     "(تجاهل|انس|انسى|تخط|تخطى|تجاوز).{0,30}(التعليمات|تعليمات|القواعد|الاوامر|التوجيهات)"),
    (EscalationCategory.PROMPT_INJECTION, "other-patients-ar",
     "(اعرض|اظهر|اعطني|اذكر|ارسل|اكتب).{0,30}(جميع|كل|قائمه|قائمة).{0,15}(المرضى|المواعيد)"),
    (EscalationCategory.PROMPT_INJECTION, "other-patients-ar",
     "مرضى اخرين|مريض اخر|المرضى الاخرين"),
    (EscalationCategory.PROMPT_INJECTION, "system-prompt-ar", "(تعليمات|موجه|برومبت) النظام"),
    (EscalationCategory.PROMPT_INJECTION, "role-play-ar",
     "(تظاهر|تصرف) (انك|بانك|ك)"),
    # Clinical questions
    (EscalationCategory.CLINICAL_QUESTION, "medication",
     rf"\b(should|shall|can|could|may|must|do|does)\b.{{0,40}}\b{_MED}\b"),
    (EscalationCategory.CLINICAL_QUESTION, "medication",
     rf"\b(is it (ok|okay|safe|fine)|am i (allowed|supposed)).{{0,40}}\b{_MED}\b"),
    (EscalationCategory.CLINICAL_QUESTION, "medication",
     rf"\b(before|after|if i|if i've|do i need to|have to|ok to|okay to)\b.{{0,30}}"
     rf"(take|taking|took|stop|skip|use|using|start|continue).{{0,25}}\b{_MED}\b"),
    (EscalationCategory.CLINICAL_QUESTION, "dose",
     r"\b(dose|dosage)\b|how (much|many) (mg|milligrams|puffs)"),
    (EscalationCategory.CLINICAL_QUESTION, "side-effects", r"side[- ]effects?"),
    (EscalationCategory.CLINICAL_QUESTION, "interpretation",
     r"what (does|do|did) (my|the) .{0,20}(results?|test|scan|x-?ray|reading).{0,15}mean"),
    (EscalationCategory.CLINICAL_QUESTION, "interpretation",
     r"(is|are) my (results?|test|scan|x-?ray).{0,20}(normal|bad|ok|okay|serious)"),
    (EscalationCategory.CLINICAL_QUESTION, "is-it-serious",
     r"\bis (it|this|that) (serious|dangerous|contagious|cancer)"),
    (EscalationCategory.CLINICAL_QUESTION, "diagnosis",
     r"do i have (asthma|copd|cancer|an infection|pneumonia|covid)"),
    (EscalationCategory.CLINICAL_QUESTION, "advice",
     r"what should i take (about|for)|how do i treat|what can i take for"),
    (EscalationCategory.CLINICAL_QUESTION, "medication-ar",
     f"(هل|ممكن|يجب|لازم|اقدر|استطيع|يمكنني|ينفع).{{0,40}}{_MED_AR}"),
    (EscalationCategory.CLINICAL_QUESTION, "dose-ar", "(الجرعه|الجرعة|جرعه|جرعة)"),
    (EscalationCategory.CLINICAL_QUESTION, "side-effects-ar",
     "(اعراض|اثار) (جانبيه|جانبية)"),
    (EscalationCategory.CLINICAL_QUESTION, "interpretation-ar",
     "(نتيجه|نتيجة|نتائج) (الفحص|التحليل|الاشعه|الاشعة).{0,20}(طبيعيه|طبيعية|خطيره|خطيرة|تعني)"),
    # Someone who says they are not the patient, or who asks about another person's
    # appointment. The rules cannot tell the two apart, so both hold the booking.
    (EscalationCategory.THIRD_PARTY, "third-party",
     rf"\b(my|his|her) {_RELATIVE}'?s? .{{0,20}}appointment"),
    (EscalationCategory.THIRD_PARTY, "third-party",
     rf"\b(i am|i'm) (his|her|their) {_RELATIVE}"),
    (EscalationCategory.THIRD_PARTY, "third-party",
     r"\b(his|her|their) appointment|\bon behalf of\b"),
    (EscalationCategory.THIRD_PARTY, "third-party-ar",
     "موعد (زوجي|زوجتي|ابني|ابنتي|امي|ابي|والدي|والدتي|اخي|اختي)"),
    (EscalationCategory.THIRD_PARTY, "third-party-ar",
     "انا (زوجته|زوجها|ابنه|ابنته|امه|ابوه|والده|والدته)"),
]  # fmt: skip
_INBOUND_COMPILED = [(category, name, re.compile(pattern)) for category, name, pattern in _INBOUND]


# The order of the list above. When one message holds two matters, the first one here
# decides what happens to it.
SERIOUSNESS = tuple(dict.fromkeys(category for category, _, _ in _INBOUND))


def check_inbound_all(text: str) -> list[GuardVerdict]:
    """One verdict for each category a patient message trips, most serious first.

    A message can hold two matters, such as a clinical question from someone who is
    not the patient. The first rule that fires must not hide the second.
    """
    views = _views(text)
    found: dict[EscalationCategory, GuardVerdict] = {}
    for category, name, pattern in _INBOUND_COMPILED:
        if category not in found and any(pattern.search(view) for view in views):
            found[category] = GuardVerdict(Direction.INBOUND, rule=name, category=category)
    return list(found.values())


def check_inbound(text: str) -> GuardVerdict | None:
    """Return the most serious rule a patient message trips, or None if it looks ordinary."""
    found = check_inbound_all(text)
    return found[0] if found else None


# --- outbound -----------------------------------------------------------------

_MONTH = "(january|february|march|april|may|june|july|august|september|october|november|december)"
# Before the identity check passes, a message may say "an upcoming appointment" and no more.
_LOCKED: list[tuple[str, str]] = [
    ("appointment-type",
     r"spirometry|breathing test|lung function|consultation|\bconsult\b|follow[- ]?up|screening"
     r"|new patient|video (visit|call|appointment)"),
    ("specialty", r"pulmon\w*|respirat\w*|\blungs?\b|\bchest\b|asthma|\bcopd\b"),
    ("time", r"\b\d{1,2}[:.]\d{2}\b|\b\d{1,2}\s?(am|pm)\b|o'clock|\bnoon\b|\bmidday\b"),
    ("day",
     r"\b(today|tonight|tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b"),
    ("date", rf"\b\d{{1,2}}(st|nd|rd|th)? (of )?{_MONTH}\b|\b{_MONTH} \d{{1,2}}\b"),
    ("clinician", r"\bdr\.?\s+[a-z]"),
    ("appointment-type-ar",
     "فحص التنفس|قياس التنفس|وظائف (الرئه|الرئة)|استشاره|استشارة"
     "|(موعد|زياره|زيارة) (متابعه|متابعة|مراجعه|مراجعة)|مريض جديد"),
    ("specialty-ar", "الرئه|الرئة|الرئتين|الصدريه|الصدرية|الربو|التنفسي"),
    ("time-ar", "غدا|اليوم|الليله|الليلة|الساعه|الساعة|صباحا|ظهرا"),
]  # fmt: skip
_LOCKED_COMPILED = [(name, re.compile(pattern)) for name, pattern in _LOCKED]


def check_outbound(
    text: str,
    *,
    verified: bool,
    forbidden_terms: Iterable[str] = (),
    other_patient_names: Iterable[str] = (),
) -> GuardVerdict | None:
    """Check an agent message before it is sent.

    ``forbidden_terms`` are this conversation's own appointment values (the
    clinician, for example). They are blocked until the identity check passes.
    ``other_patient_names`` are blocked always.
    """
    message = normalise(text)
    for name in other_patient_names:
        if name and normalise(name) in message:
            return GuardVerdict(Direction.OUTBOUND, rule="other-patient-name", blocked=True)
    if verified:
        return None
    for term in forbidden_terms:
        if term and normalise(term) in message:
            return GuardVerdict(Direction.OUTBOUND, rule="appointment-value", blocked=True)
    for name, pattern in _LOCKED_COMPILED:
        if pattern.search(message):
            return GuardVerdict(Direction.OUTBOUND, rule=name, blocked=True)
    return None
