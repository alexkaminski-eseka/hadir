// The API contract, as the frontend uses it.

export type CardState =
  | "OPEN"
  | "SCHEDULED"
  | "AT_RISK"
  | "IN_OUTREACH"
  | "CONFIRMED"
  | "RESCHEDULED"
  | "VIDEO"
  | "FREED"
  | "OFFER_PENDING"
  | "REFILLED"
  | "ESCALATED"
  | "RESOLVED_BY_PERSON";

export type Card = {
  slot_id: string;
  start: string;
  end: string;
  type: string;
  resource: string;
  // A newer server may send a state this list does not hold. The screens show it in plain
  // words and never fail on it.
  state: CardState;
  patient_name: string | null;
  // Marks, as plain words: "demo", "late new patient", "held", "with visit" (a breathing
  // test booked with a visit: the card carries the visit's state and the patient's name),
  // "test to arrange" (a new patient's visit with no test: a person has to arrange one),
  // "no test needed" (the doctor gave the test up) and "kept for visit" (a free time that
  // waits for whoever takes the visit before it). A mark not in this list shows as it is.
  badges: string[];
  // Set only while a breathing test is booked with a visit. On the visit's card it is the
  // test's slot, on the test's card it is the visit's slot. It ties the two cards together
  // on the sheet and decides nothing else.
  paired_slot_id?: string | null;
  // True if a coordinator can say here that no breathing test is needed. Not sent by an
  // older server.
  can_release_test?: boolean;
};

export type Ledger = {
  at_risk: number;
  at_risk_value_aed: number;
  resolved: number;
  confirmed: number;
  rescheduled: number;
  converted_to_video: number;
  slots_freed: number;
  slots_refilled: number;
  refilled_value_aed: number;
  conversations_completed: number;
  minutes_saved: number;
  open_escalations: number;
  urgent_open_escalations: number;
  // Attended value against a day with no outreach. Known only when the patients are
  // simulated, so it is null in any other run.
  protected_aed_simulated: number | null;
};

export type RunState =
  "RUNNING" | "PAUSED" | "FINISHED" | "FAILED" | "INTERRUPTED" | "BLOCKED_BY_QUIET_HOURS";

export type Run = { run_id: string; state: RunState };

// Who plays the patients of the next run. "off" means a run only scores and flags.
export type PatientsChoice = "scripted" | "model";
export type Patients = {
  choice: PatientsChoice | "off";
  can_change: boolean;
  choices: { value: PatientsChoice; label: string; available: boolean; why_not: string | null }[];
};

export type Status = {
  clinic_name: string;
  date: string;
  clinic_time: string;
  scored_by: string;
  answered_by: string;
  guarded_by: string;
  patients_played_by: string;
  run: Run | null;
  live_join: { enabled: boolean; used: number; max: number };
  events: number;
  // Not sent by a server where the choice of patients cannot be changed while it runs.
  patients?: Patients;
};

export type Escalation = {
  escalation_id: string;
  conversation_id: string;
  category: string;
  urgency: "URGENT" | "ROUTINE";
  // True if it stopped the conversation. Not sent by an older server.
  blocking?: boolean;
  status: string;
  summary: string;
  suggested_action: string;
  patient_name: string;
  patient_phone: string;
  raised_at: string;
};

export type ConversationStatus = "ACTIVE" | "PAUSED_FOR_HUMAN" | "CLOSED";

export type ConversationRow = {
  id: string;
  purpose: "OUTREACH" | "BACKFILL";
  status: ConversationStatus;
  identity: string;
  outcome: string | null;
  patient_name: string;
  slot_id: string | null;
  persona: string | null;
  // How many of its escalations still wait for a coordinator. Not sent by an older server.
  open_escalations?: number;
};

export type Message = {
  seq: number;
  role: "patient" | "agent" | "clinic" | "system";
  text: string;
  at: string;
};

export type ClinicEvent = {
  seq: number;
  type: string;
  actor: string;
  at: string;
  conversation_id: string | null;
  run_id: string | null;
  payload: Record<string, unknown>;
};

export type Trace = {
  conversation: ConversationRow & { language: string };
  messages: Message[];
  events: ClinicEvent[];
};

export type PendingCard =
  { kind: "IDENTITY_FORM" } | { kind: "WARNING"; text: string; choices: string[] } | null;

// The patient's own visit. The server sends it only once the identity check has passed.
export type Visit = {
  type: string;
  start: string;
  modality: "IN_PERSON" | "VIDEO";
  status: string;
  // When the breathing test booked with this visit starts, if there is one.
  test_start?: string | null;
};

// A short answer the patient's screen offers as a button. A tap sends `text` as an
// ordinary message, so it does nothing that typing the same words would not.
export type Suggestion = { label: string; text: string };

export type PatientView = {
  status: ConversationStatus;
  identity: "UNVERIFIED" | "VERIFIED" | "FAILED";
  language: string;
  messages: Message[];
  pending_card: PendingCard;
  visit: Visit | null;
  suggestions: Suggestion[];
  clinic_name?: string;
};

export type JoinLink = { enabled: boolean; path: string | null; base_url: string | null };

export type Joined = { token: string; first_name: string; date_of_birth: string };

// Every event type the stream can send. A browser only delivers named events it listens for.
export const EVENT_TYPES = [
  "DayLoaded",
  "AppointmentScored",
  "AppointmentFlaggedAtRisk",
  "OutreachStarted",
  "IdentityVerified",
  "IdentityFailed",
  "DetailsDisclosed",
  "AppointmentConfirmed",
  "SlotHeld",
  "HoldExpired",
  "PolicyWarningShown",
  "PolicyWarningAcknowledged",
  "AppointmentRescheduled",
  "AppointmentConvertedToVideo",
  "AppointmentCancelled",
  "SlotFreed",
  "ReasonRecorded",
  "OfferMade",
  "OfferAccepted",
  "OfferDeclined",
  "OfferExpired",
  "GuardTriggered",
  "EscalationRaised",
  "EscalationResolved",
  "ConversationPaused",
  "ConversationResumed",
  "OutreachCompleted",
  "InsightProposed",
  "PairedTestBooked",
  "PairedTestMoved",
  "PairedTestReleased",
] as const;

export class ApiError extends Error {
  constructor(
    public status: number,
    public code: string,
  ) {
    super(code);
  }
}

async function call<T>(path: string, init: RequestInit = {}): Promise<T> {
  const response = await fetch(path, {
    ...init,
    headers: { "Content-Type": "application/json", ...init.headers },
  });
  if (response.status === 204) return undefined as T;
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new ApiError(response.status, body.error ?? "ERROR");
  return body as T;
}

const post = (body: unknown = {}): RequestInit => ({ method: "POST", body: JSON.stringify(body) });

export const coordinator = {
  login: (key: string) => call<void>("/api/coordinator/session", post({ key })),
  logout: () => call<void>("/api/coordinator/session", { method: "DELETE" }),
  status: () => call<Status>("/api/coordinator/status"),
  startRun: () => call<Run>("/api/coordinator/runs", post()),
  pauseRun: (runId: string) =>
    call<Run>(`/api/coordinator/runs/${encodeURIComponent(runId)}/pause`, post()),
  resumeRun: (runId: string) =>
    call<Run>(`/api/coordinator/runs/${encodeURIComponent(runId)}/resume`, post()),
  choosePatients: (choice: PatientsChoice) =>
    call<Patients>("/api/coordinator/patients", post({ choice })),
  grid: () => call<{ date: string; cards: Card[] }>("/api/coordinator/grid"),
  ledger: (runId?: string) =>
    call<Ledger>(`/api/coordinator/ledger${runId ? `?run_id=${encodeURIComponent(runId)}` : ""}`),
  conversations: () => call<{ conversations: ConversationRow[] }>("/api/coordinator/conversations"),
  trace: (id: string) => call<Trace>(`/api/coordinator/conversations/${encodeURIComponent(id)}`),
  escalations: () => call<{ escalations: Escalation[] }>("/api/coordinator/escalations"),
  resolve: (id: string, resumeConversation: boolean) =>
    call<unknown>(
      `/api/coordinator/escalations/${encodeURIComponent(id)}/resolve`,
      post({ decision: "RESOLVED", note: "", resume_conversation: resumeConversation }),
    ),
  approveCancellation: (id: string) =>
    call<unknown>(
      `/api/coordinator/escalations/${encodeURIComponent(id)}/approve-cancellation`,
      post({ note: "" }),
    ),
  // The doctor says a visit needs no breathing test. The slot is the one of the card the
  // coordinator acted on. The answer names the test's slot, whose time is then free.
  releaseTest: (slotId: string) =>
    call<{ slot_id: string; status: string }>(
      `/api/coordinator/slots/${encodeURIComponent(slotId)}/release-test`,
      post(),
    ),
  reset: () => call<void>("/api/coordinator/demo/reset", post()),
  joinLink: () => call<JoinLink>("/api/coordinator/demo/join-link"),
};

// The token comes from the link's fragment and only ever travels in a header.
export function patientApi(token: string) {
  const headers = { Authorization: `Bearer ${token}` };
  return {
    conversation: () => call<PatientView>("/api/patient/conversation", { headers }),
    messages: (after: number) =>
      call<PatientView>(`/api/patient/messages?after=${after}`, { headers }),
    send: (text: string) =>
      call<PatientView>("/api/patient/messages", { ...post({ text }), headers }),
    identity: (dateOfBirth: string) =>
      call<PatientView>("/api/patient/identity", {
        ...post({ date_of_birth: dateOfBirth }),
        headers,
      }),
    acknowledge: (choice: string) =>
      call<PatientView>("/api/patient/acknowledge", { ...post({ choice }), headers }),
  };
}

export const joinDemo = (code: string, firstName: string) =>
  call<Joined>("/api/demo/join", post({ code, first_name: firstName }));
