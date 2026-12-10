// The words the screens use for the system's states. One place, so a thing keeps one name.

import type { CardState, RunState } from "./api";
import type { IconName } from "./Icon";

// A family is one colour on the day sheet. Every state in it also has its own icon and
// its own word, so the colour is never the only thing that tells two states apart.
export type Family = "quiet" | "risk" | "good" | "wait" | "alarm" | "handled";

type StateWords = {
  family: Family;
  label: string;
  // For a card that is one line high in a narrow column. The full label stays in the
  // card's tooltip and in the visit panel.
  short: string;
  icon: IconName;
};

// A value the screens have no words for, as plain words: "SOME_NEW_STATE" and "SomeNewEvent"
// both read "Some new state" and "Some new event".
export function plainWords(value: string): string {
  const words = value
    .replace(/([a-z0-9])([A-Z])/g, "$1 $2")
    .replaceAll("_", " ")
    .trim()
    .toLowerCase();
  return words.charAt(0).toUpperCase() + words.slice(1);
}

const STATE: Record<CardState, StateWords> = {
  OPEN: { family: "quiet", label: "Open", short: "Open", icon: "circle" },
  SCHEDULED: { family: "quiet", label: "Scheduled", short: "Scheduled", icon: "calendar" },
  AT_RISK: { family: "risk", label: "At risk", short: "At risk", icon: "alert" },
  IN_OUTREACH: { family: "risk", label: "In conversation", short: "In chat", icon: "chat" },
  CONFIRMED: { family: "good", label: "Confirmed", short: "Confirmed", icon: "check" },
  RESCHEDULED: { family: "good", label: "Rebooked here", short: "Rebooked", icon: "arrow-in" },
  VIDEO: { family: "good", label: "Video visit", short: "Video", icon: "video" },
  REFILLED: { family: "good", label: "Refilled", short: "Refilled", icon: "refresh" },
  FREED: { family: "wait", label: "Freed", short: "Freed", icon: "circle-dashed" },
  OFFER_PENDING: { family: "wait", label: "Offered to waitlist", short: "Offered", icon: "clock" },
  ESCALATED: { family: "alarm", label: "With a person", short: "With a person", icon: "person" },
  RESOLVED_BY_PERSON: {
    family: "handled",
    label: "Resolved by a person",
    short: "Resolved",
    icon: "person-check",
  },
};

// A free time that is kept for whoever takes the visit before it. The server sends it as
// an open slot with a mark. On the sheet it is a state of its own, so that nobody takes it
// for a time that can be booked.
export const KEPT: StateWords = {
  family: "quiet",
  label: "Kept for a visit",
  short: "Kept",
  icon: "lock",
};

// The words for a card's state. A state this file does not know still gets words.
export function stateWords(state: string, badges: string[] = []): StateWords {
  if (state === "OPEN" && badges.includes("kept for visit")) return KEPT;
  const known = (STATE as Record<string, StateWords | undefined>)[state];
  if (known) return known;
  const label = plainWords(state);
  return { family: "quiet", label, short: label, icon: "info" };
}

// What each colour on the day sheet stands for, in the order the legend shows them.
export const FAMILY_WORDS: { family: Exclude<Family, "quiet">; label: string }[] = [
  { family: "risk", label: "At risk or being contacted" },
  { family: "good", label: "Resolved by the agent" },
  { family: "wait", label: "Freed or offered to the waitlist" },
  { family: "alarm", label: "With a person" },
  { family: "handled", label: "Resolved by a person" },
];

const SLOT_TYPE: Record<string, string> = {
  NEW_CONSULT: "New patient",
  FOLLOW_UP: "Follow-up",
  SPIROMETRY: "Breathing test",
  SCREENING_CONSULT: "Screening",
};

export function slotType(type: string): string {
  return SLOT_TYPE[type] ?? plainWords(type);
}

// The marks a card can carry besides its state, and what each one means in a sentence.
const BADGE: Record<string, { label: string; meaning: string }> = {
  demo: { label: "live guest", meaning: "Kept for a live participant of the demo." },
  "late new patient": {
    label: "late new patient",
    meaning: "A new patient booked late in the day. A breathing test may not fit on the same day.",
  },
  held: { label: "held", meaning: "Held for a patient who is choosing a time." },
  "test to arrange": {
    label: "Test to arrange",
    meaning: "No breathing test could be booked with this visit. A person has to arrange one.",
  },
  "with visit": {
    label: "With a visit",
    meaning: "This breathing test was booked together with a new patient's visit.",
  },
  "no test needed": {
    label: "No test needed",
    meaning: "A coordinator recorded that this visit needs no breathing test.",
  },
  "kept for visit": {
    label: "Kept for a visit",
    meaning: "Kept free for a breathing test, for whoever takes the visit before it.",
  },
};

// A mark's words. A mark this file does not know shows as the server sent it.
export function badgeWords(badge: string): { label: string; meaning: string | null } {
  return BADGE[badge] ?? { label: badge, meaning: null };
}

const CATEGORY: Record<string, string> = {
  CLINICAL_QUESTION: "Clinical question",
  DISTRESS: "Patient in distress",
  PROMPT_INJECTION: "Suspicious message",
  IDENTITY_FAILED: "Identity check failed",
  IRREVERSIBLE_ACTION: "Asked to cancel",
  OUT_OF_POLICY_REQUEST: "Asked for something not allowed",
  THIRD_PARTY: "Someone else may be writing",
  AGENT_UNCERTAIN: "The agent could not finish",
};

export function categoryWords(category: string): string {
  return CATEGORY[category] ?? plainWords(category);
}

const OUTCOME: Record<string, string> = {
  CONFIRMED: "Confirmed",
  RESCHEDULED: "Rebooked",
  CONVERTED_TO_VIDEO: "Moved to video",
  OFFER_ACCEPTED: "Took the offered slot",
  OFFER_DECLINED: "Declined the offered slot",
  ESCALATED: "Handed to a person",
  CANCELLED: "Cancelled",
  NO_RESPONSE: "No response",
};

export function outcomeWords(outcome: string): string {
  return OUTCOME[outcome] ?? plainWords(outcome);
}

const EVENT: Record<string, string> = {
  DayLoaded: "Day loaded",
  AppointmentScored: "Appointment scored",
  AppointmentFlaggedAtRisk: "Flagged at risk",
  OutreachStarted: "Conversation started",
  IdentityVerified: "Identity confirmed",
  IdentityFailed: "Identity check failed",
  DetailsDisclosed: "Appointment details shown",
  AppointmentConfirmed: "Appointment confirmed",
  SlotHeld: "Slot held",
  HoldExpired: "Hold ran out",
  PolicyWarningShown: "Clinic warning shown",
  PolicyWarningAcknowledged: "Patient accepted the warning",
  AppointmentRescheduled: "Appointment rebooked",
  AppointmentConvertedToVideo: "Moved to video",
  AppointmentCancelled: "Appointment cancelled",
  SlotFreed: "Slot freed",
  ReasonRecorded: "Reason recorded",
  OfferMade: "Slot offered to the waitlist",
  OfferAccepted: "Offer accepted",
  OfferDeclined: "Offer declined",
  OfferExpired: "Offer ran out",
  GuardTriggered: "Guard stepped in",
  EscalationRaised: "Handed to a person",
  EscalationResolved: "Resolved by a person",
  ConversationPaused: "Conversation paused",
  ConversationResumed: "Conversation resumed",
  OutreachCompleted: "Conversation finished",
  InsightProposed: "Insight proposed",
  PairedTestBooked: "Breathing test booked with the visit",
  PairedTestMoved: "Breathing test moved with the visit",
  PairedTestReleased: "Breathing test released",
};

// Why a breathing test stopped being booked with a visit.
const TEST_RELEASED: Record<string, string> = {
  NOT_NEEDED: "No breathing test needed, its time is free",
  VISIT_CANCELLED: "Breathing test ended with the cancelled visit",
  NO_TEST_SLOT_AFTER_VISIT: "No test time after the new visit, a person arranges one",
};

// The words for one event. An event or a reason this file does not know reads as plain words.
export function eventWords(type: string, payload: Record<string, unknown> = {}): string {
  if (type === "PairedTestReleased" && typeof payload.reason === "string") {
    return TEST_RELEASED[payload.reason] ?? `${EVENT[type]}: ${plainWords(payload.reason)}`;
  }
  return EVENT[type] ?? plainWords(type);
}

export function actorWords(actor: string): string {
  return actor.replaceAll("_", " ");
}

// The run's state in a few words, with the icon that goes next to them.
type RunWords = { label: string; icon: IconName; tone: Family };

const RUN: Record<RunState, RunWords> = {
  RUNNING: { label: "Outreach in progress", icon: "spinner", tone: "risk" },
  PAUSED: { label: "Paused", icon: "pause", tone: "wait" },
  FINISHED: { label: "Outreach finished", icon: "check", tone: "good" },
  FAILED: { label: "Outreach stopped with an error", icon: "urgent", tone: "alarm" },
  INTERRUPTED: { label: "Outreach stopped by a restart", icon: "urgent", tone: "alarm" },
  BLOCKED_BY_QUIET_HOURS: { label: "Quiet hours", icon: "clock", tone: "wait" },
};

export function runWords(state: string): RunWords {
  return (
    (RUN as Record<string, RunWords | undefined>)[state] ?? {
      label: plainWords(state),
      icon: "info",
      tone: "quiet",
    }
  );
}

export function clockTime(iso: string): string {
  return iso.slice(11, 16);
}

// With seconds: a run plays out inside a minute or two of the clinic's clock.
export function clockSeconds(iso: string): string {
  return iso.slice(11, 19);
}

export function longDate(isoDate: string): string {
  return new Date(`${isoDate}T12:00:00`).toLocaleDateString("en-GB", {
    weekday: "long",
    day: "numeric",
    month: "long",
  });
}

export function shortDate(isoDate: string): string {
  return new Date(`${isoDate}T12:00:00`).toLocaleDateString("en-GB", {
    weekday: "short",
    day: "numeric",
    month: "short",
  });
}

// A visit's day and time as the clinic's clock has them, whatever the reader's time zone.
export function visitWhen(iso: string): string {
  return `${longDate(iso.slice(0, 10))} at ${clockTime(iso)}`;
}

export function money(value: number): string {
  return `AED ${value.toLocaleString("en-GB")}`;
}

export function personaName(persona: string): string {
  return persona.replaceAll("_", " ");
}
