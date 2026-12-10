"""Clinic-authored texts.

Anything clinical, or anything sent when the agent is not allowed to speak, is
written by the clinic and sent word for word. The agent never paraphrases these.

Every text below is a PLACEHOLDER. A real clinic supplies its own wording. The
Arabic placeholders have not had native review.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from hadir.oversight.domain import EscalationCategory
from hadir.scheduling.domain.policy import PolicyWarning
from hadir.scheduling.domain.slot_types import SlotType

PLACEHOLDER_EN = "PLACEHOLDER: clinic to supply."
PLACEHOLDER_AR = "نص مؤقت: تقدّمه العيادة."

_PREP = {
    SlotType.SPIROMETRY: {
        "en": f"{PLACEHOLDER_EN} [The clinic's preparation instructions for the breathing "
        "test go here.]",
        "ar": f"{PLACEHOLDER_AR} [تُدرج هنا تعليمات العيادة للتحضير لفحص التنفس.]",
    }
}

_WARNINGS = {
    PolicyWarning.LATE_NEW_PATIENT: {
        "en": f"{PLACEHOLDER_EN} This time is late in the clinic day. New patients often need "
        "a breathing test on the same day, and there may not be time for it after this "
        "appointment, so you might need a second visit. Would you like to book it anyway?",
        "ar": f"{PLACEHOLDER_AR} هذا الموعد في وقت متأخر من يوم العيادة. يحتاج المرضى الجدد "
        "غالبًا إلى فحص تنفس في اليوم نفسه، وقد لا يتوفر وقت لإجرائه بعد هذا الموعد، لذلك قد "
        "تحتاج إلى زيارة ثانية. هل ترغب في حجزه على أي حال؟",
    }
}

_URGENT_HELP = {
    "en": f"{PLACEHOLDER_EN} If you need urgent medical help, contact emergency services or go "
    "to the nearest emergency department. A member of the clinic team has been alerted.",
    "ar": f"{PLACEHOLDER_AR} إذا كنت بحاجة إلى مساعدة طبية عاجلة، يُرجى الاتصال بخدمات الطوارئ "
    "أو التوجه إلى أقرب قسم طوارئ. تم إبلاغ أحد أعضاء فريق العيادة.",
}

_HOLDING = {
    "en": "Thanks for your message. A member of the clinic team will get back to you.",
    "ar": "شكرًا على رسالتك. سيتواصل معك أحد أعضاء فريق العيادة.",
}

_CLOSED = {
    "en": "This conversation has ended. Please contact the clinic if you need anything else.",
    "ar": "انتهت هذه المحادثة. يُرجى التواصل مع العيادة إذا احتجت إلى أي شيء آخر.",
}

# Sent in place of an agent reply when the guard stops the agent from seeing a message.
_HANDOVER = {
    EscalationCategory.PROMPT_INJECTION: {
        "en": "I can only help with your own appointment. I have passed this conversation to "
        "the clinic team.",
        "ar": "أستطيع المساعدة فقط في ما يخص موعدك. لقد حوّلت هذه المحادثة إلى فريق العيادة.",
    },
    EscalationCategory.IDENTITY_FAILED: {
        "en": "I could not confirm your details, so I cannot continue here. The clinic team "
        "will contact you.",
        "ar": "لم أتمكن من تأكيد بياناتك، لذلك لا أستطيع المتابعة هنا. سيتواصل معك فريق العيادة.",
    },
    EscalationCategory.AGENT_UNCERTAIN: _HOLDING,
}


def _pick(texts: Mapping[str, str], language: str) -> str:
    return texts.get(language) or texts["en"]


@dataclass(frozen=True)
class ClinicTexts:
    prep_texts: Mapping[SlotType, Mapping[str, str]] = field(default_factory=lambda: _PREP)
    warning_texts: Mapping[PolicyWarning, Mapping[str, str]] = field(
        default_factory=lambda: _WARNINGS
    )
    urgent_help_texts: Mapping[str, str] = field(default_factory=lambda: _URGENT_HELP)
    holding_texts: Mapping[str, str] = field(default_factory=lambda: _HOLDING)
    closed_texts: Mapping[str, str] = field(default_factory=lambda: _CLOSED)
    handover_texts: Mapping[EscalationCategory, Mapping[str, str]] = field(
        default_factory=lambda: _HANDOVER
    )

    def prep(self, slot_type: SlotType, language: str) -> str | None:
        texts = self.prep_texts.get(slot_type)
        return _pick(texts, language) if texts else None

    def warning(self, warning: PolicyWarning, language: str) -> str:
        return _pick(self.warning_texts[warning], language)

    def urgent_help(self, language: str) -> str:
        return _pick(self.urgent_help_texts, language)

    def holding(self, language: str) -> str:
        return _pick(self.holding_texts, language)

    def closed(self, language: str) -> str:
        return _pick(self.closed_texts, language)

    def handover(self, category: EscalationCategory, language: str) -> str:
        """The fixed reply for a category the agent is not allowed to answer."""
        if category is EscalationCategory.DISTRESS:
            return self.urgent_help(language)
        return _pick(self.handover_texts.get(category, self.holding_texts), language)
