import { useCallback, useEffect, useRef, useState } from "react";

import {
  ApiError,
  EVENT_TYPES,
  coordinator,
  type Card,
  type ClinicEvent,
  type ConversationRow,
  type Escalation,
  type Ledger,
  type Patients,
  type PatientsChoice,
  type Status,
} from "../api";
import { Icon } from "../Icon";
import { clockTime, longDate, runWords, shortDate } from "../words";
import { ConfirmDialog } from "./ConfirmDialog";
import { DaySheet, isPairedTest } from "./DaySheet";
import { JoinPanel } from "./JoinPanel";
import { LedgerRow } from "./LedgerRow";
import { Login } from "./Login";
import { Queue } from "./Queue";
import { VisitDrawer } from "./VisitDrawer";

type Snapshot = {
  status: Status;
  cards: Card[];
  ledger: Ledger;
  escalations: Escalation[];
  conversations: ConversationRow[];
};

// What the panel over the side shows: a slot of the day sheet, or one conversation.
type Open = { slotId: string } | { conversationId: string };

// The one action that is at work now. Nothing else starts until it has ended.
type Busy =
  | { what: "start" | "pause" | "resume" | "reset" | "logout" | "patients" | "release" }
  | { what: "slip"; escalationId: string; doing: "resolve" | "hand-back" | "cancel" };

// A question the console asks before it goes ahead.
type Ask = { what: "reset" } | { what: "release"; card: Card };

async function load(): Promise<Snapshot> {
  const status = await coordinator.status();
  const [grid, ledger, escalations, conversations] = await Promise.all([
    coordinator.grid(),
    coordinator.ledger(status.run?.run_id),
    coordinator.escalations(),
    coordinator.conversations(),
  ]);
  return {
    status,
    cards: grid.cards,
    ledger,
    escalations: escalations.escalations,
    conversations: conversations.conversations,
  };
}

export function Console() {
  const [phase, setPhase] = useState<"checking" | "login" | "ready">("checking");
  const [snapshot, setSnapshot] = useState<Snapshot | null>(null);
  const [activity, setActivity] = useState<ClinicEvent[]>([]);
  const [open, setOpen] = useState<Open | null>(null);
  const [showJoin, setShowJoin] = useState(false);
  const [ask, setAsk] = useState<Ask | null>(null);
  const [busy, setBusy] = useState<Busy | null>(null);
  // The server did not answer. Goes away by itself with the next answer.
  const [problem, setProblem] = useState<string | null>(null);
  // The server refused an action. Stays until it is closed or another action starts.
  const [refused, setRefused] = useState<string | null>(null);
  const [quietHours, setQuietHours] = useState(false);
  const [cannotPause, setCannotPause] = useState(false);
  const refreshTimer = useRef<number | undefined>(undefined);
  const position = useRef(0); // the last event this console has accounted for

  const refresh = useCallback(async () => {
    try {
      const next = await load();
      position.current = Math.max(position.current, next.status.events);
      setSnapshot(next);
      setPhase("ready");
      setProblem(null);
    } catch (error) {
      if (error instanceof ApiError && error.status === 401) setPhase("login");
      else setProblem("The server did not answer. Check that it is running, then reload.");
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  // Live events. Each one is shown in the activity list and triggers one refresh of the
  // grid and the ledger; a burst of events is folded into a single refresh.
  useEffect(() => {
    if (phase !== "ready") return;
    const stream = new EventSource(`/api/coordinator/events/stream?after=${position.current}`);
    const onEvent = (message: MessageEvent<string>) => {
      const event = JSON.parse(message.data) as ClinicEvent;
      position.current = Math.max(position.current, event.seq);
      setActivity((before) => [event, ...before].slice(0, 80));
      window.clearTimeout(refreshTimer.current);
      refreshTimer.current = window.setTimeout(() => void refresh(), 150);
    };
    const onReset = () => {
      position.current = 0; // a fresh clinic: its log starts again from the top
      setActivity([]);
      setOpen(null);
      setAsk(null);
      setQuietHours(false);
      void refresh();
    };
    for (const type of EVENT_TYPES) stream.addEventListener(type, onEvent);
    stream.addEventListener("reset", onReset);
    return () => {
      stream.close();
      window.clearTimeout(refreshTimer.current);
    };
  }, [phase, refresh]);

  // A run ends without an event of its own, and its last event can come some seconds before
  // the end. So the refresh that the last event triggers may still say "in progress". While
  // a run is in progress or paused, ask for its state every two seconds, and refresh once it
  // is no longer what the screen shows.
  const runState = snapshot?.status.run?.state;
  useEffect(() => {
    if (phase !== "ready" || (runState !== "RUNNING" && runState !== "PAUSED")) return;
    const look = () =>
      coordinator
        .status()
        .then((status) => {
          if (status.run?.state !== runState) void refresh();
        })
        .catch(() => undefined); // the next refresh reports a server that does not answer
    const timer = window.setInterval(look, 2000);
    return () => window.clearInterval(timer);
  }, [phase, runState, refresh]);

  // Runs one action against the server, then looks at the server again. If the server
  // refuses, the reader is told why in plain words, and the screen is brought up to date,
  // because a refusal often means that it was behind.
  const act = async (
    what: Busy,
    action: () => Promise<unknown>,
    whenRefused: (error: ApiError | null) => string,
  ) => {
    setBusy(what);
    setRefused(null);
    try {
      await action();
      await refresh();
    } catch (error) {
      if (error instanceof ApiError && error.status === 401) setPhase("login");
      else {
        setRefused(whenRefused(error instanceof ApiError ? error : null));
        await refresh();
      }
    } finally {
      setBusy(null);
    }
  };

  if (phase === "checking") {
    return (
      <main className="loading">
        {problem ? (
          <p className="problem" role="alert">
            <Icon name="urgent" />
            <span className="problem__text">{problem}</span>
            <button type="button" className="button button--small" onClick={() => void refresh()}>
              Try again
            </button>
          </p>
        ) : (
          <p role="status">
            <Icon name="spinner" className="icon--spin" /> Loading the console.
          </p>
        )}
      </main>
    );
  }
  if (phase === "login" || !snapshot) return <Login onLoggedIn={refresh} />;

  const { status, cards, ledger, escalations, conversations } = snapshot;
  const run = status.run;
  const locked = busy !== null;

  // The conversation about a slot. If the slot had more than one, an open one comes before a
  // closed one, and a later one before an earlier one. A breathing test that is booked with a
  // visit has no conversation of its own: the visit's conversation is about both.
  const conversationAt = (slotId: string) => {
    const latestFirst = conversations.filter((row) => row.slot_id === slotId).reverse();
    return latestFirst.find((row) => row.status !== "CLOSED") ?? latestFirst[0];
  };
  const pairOf = (card: Card) =>
    card.paired_slot_id ? cards.find((other) => other.slot_id === card.paired_slot_id) : undefined;
  const conversationFor = (card: Card) =>
    conversationAt(card.slot_id) ??
    (card.paired_slot_id ? conversationAt(card.paired_slot_id) : undefined);

  let shown: {
    key: string;
    card: Card | null;
    conversationId: string | null;
    row: ConversationRow | null;
  } | null = null;
  if (open && "slotId" in open) {
    const card = cards.find((other) => other.slot_id === open.slotId);
    if (card) {
      const row = conversationFor(card) ?? null;
      shown = { key: card.slot_id, card, conversationId: row?.id ?? null, row };
    }
  } else if (open) {
    const row = conversations.find((other) => other.id === open.conversationId) ?? null;
    const card = cards.find((other) => other.slot_id === row?.slot_id) ?? null;
    shown = { key: open.conversationId, card, conversationId: open.conversationId, row };
  }
  // While a layer lies over the page, the page under it is out of reach.
  const covered = shown !== null || showJoin || ask !== null;

  const start = () =>
    act(
      { what: "start" },
      async () => {
        const started = await coordinator.startRun();
        setQuietHours(started.state === "BLOCKED_BY_QUIET_HOURS");
      },
      (error) =>
        error?.code === "RUN_ALREADY_STARTED"
          ? "This demo has had its run. Reset the demo to run it again."
          : "The run could not be started. Reset the demo and try again.",
    );
  const pause = (runId: string) =>
    act(
      { what: "pause" },
      () => coordinator.pauseRun(runId),
      (error) => {
        if (error?.code === "RUN_NOT_RUNNING")
          return "The run is no longer in progress, so there was nothing to pause.";
        if (error?.status === 404 || error?.status === 405) {
          setCannotPause(true);
          return "This server cannot pause a run.";
        }
        return "The run could not be paused.";
      },
    );
  const resume = (runId: string) =>
    act(
      { what: "resume" },
      () => coordinator.resumeRun(runId),
      (error) =>
        error?.code === "RUN_NOT_PAUSED"
          ? "The run is not paused, so there was nothing to resume."
          : "The run could not be resumed.",
    );
  const reset = () =>
    act({ what: "reset" }, coordinator.reset, () => "The demo could not be reset.");
  const choosePatients = (choice: PatientsChoice) =>
    act(
      { what: "patients" },
      async () => {
        const patients = await coordinator.choosePatients(choice);
        setSnapshot((before) => before && { ...before, status: { ...before.status, patients } });
      },
      (error) =>
        error?.code === "RUN_IN_PROGRESS"
          ? "The patients cannot be changed while a run is in progress or paused."
          : error?.code === "PATIENTS_NOT_AVAILABLE"
            ? "That choice is not available on this server."
            : "The patients could not be changed.",
    );
  const releaseTest = (card: Card) =>
    act(
      { what: "release" },
      () => coordinator.releaseTest(card.slot_id),
      (error) =>
        error?.code === "RULE_VIOLATION"
          ? "There was no breathing test to give up there. Nothing changed."
          : error?.status === 404
            ? "That time is no longer on the day sheet. Nothing changed."
            : "The breathing test could not be given up. Nothing changed.",
    );

  const words = run ? runWords(run.state) : null;

  return (
    <div className="shell">
      <a className="skip" href="#rail">
        Skip to what needs a person
      </a>
      <header className="topbar" inert={covered}>
        <h1 className="wordmark">
          Hadir <span lang="ar">حاضر</span>
        </h1>
        <p className="topbar__place">
          <span className="topbar__clinic">{status.clinic_name}</span>
          <span className="topbar__day">Day sheet for {longDate(status.date)}</span>
        </p>
        <ClinicClock time={status.clinic_time} still={run?.state === "PAUSED"} />
        <div className="topbar__actions">
          <div className="topbar__run">
            <p className={`run-state run-state--${words?.tone ?? "quiet"}`} role="status">
              {words && (
                <>
                  <Icon
                    name={words.icon}
                    className={run?.state === "RUNNING" ? "icon--spin" : undefined}
                  />
                  {words.label}
                </>
              )}
            </p>
            {!run && (
              <button
                type="button"
                className="button button--primary"
                disabled={locked}
                onClick={() => void start()}
              >
                <Icon name="play" />
                {busy?.what === "start" ? "Starting…" : "Start tomorrow's outreach"}
              </button>
            )}
            {run?.state === "RUNNING" && !cannotPause && (
              <button
                type="button"
                className="button"
                disabled={locked}
                onClick={() => void pause(run.run_id)}
              >
                <Icon name="pause" />
                {busy?.what === "pause" ? "Pausing…" : "Pause the run"}
              </button>
            )}
            {run?.state === "PAUSED" && (
              <button
                type="button"
                className="button button--primary"
                disabled={locked}
                onClick={() => void resume(run.run_id)}
              >
                <Icon name="play" />
                {busy?.what === "resume" ? "Resuming…" : "Resume the run"}
              </button>
            )}
          </div>
          <span className="topbar__sep" aria-hidden="true" />
          {status.live_join.enabled && (
            <button type="button" className="button" onClick={() => setShowJoin(true)}>
              <Icon name="qr" />
              Join code
            </button>
          )}
          <button
            type="button"
            className="button"
            disabled={locked}
            onClick={() =>
              run !== null || status.live_join.used > 0 ? setAsk({ what: "reset" }) : void reset()
            }
          >
            <Icon name="refresh" />
            {busy?.what === "reset" ? "Resetting…" : "Reset the demo"}
          </button>
          <button
            type="button"
            className="button button--quiet"
            disabled={locked}
            onClick={() =>
              void act({ what: "logout" }, coordinator.logout, () => "Could not log out.")
            }
          >
            Log out
          </button>
        </div>
      </header>

      <section className="runline" aria-labelledby="real-title" inert={covered}>
        <h2 className="runline__title" id="real-title">
          What is real in this run
        </h2>
        <dl className="provenance">
          <div>
            <dt>Risk scores</dt>
            <dd>{status.scored_by}</dd>
          </div>
          <div>
            <dt>Agent</dt>
            <dd>{status.answered_by}</dd>
          </div>
          <div>
            <dt>Guard</dt>
            <dd>{status.guarded_by}</dd>
          </div>
          <div>
            <dt>Patients</dt>
            <dd>{status.patients_played_by}</dd>
          </div>
        </dl>
        {status.patients && status.patients.choice !== "off" && (
          <PatientsControl
            patients={status.patients}
            runState={run?.state}
            locked={locked}
            onChoose={(choice) => void choosePatients(choice)}
          />
        )}
      </section>

      <main className="main" id="content" tabIndex={-1} inert={covered}>
        {problem && (
          <p className="problem" role="alert">
            <Icon name="urgent" />
            <span className="problem__text">{problem}</span>
          </p>
        )}
        {refused && (
          <p className="problem" role="alert">
            <Icon name="urgent" />
            <span className="problem__text">{refused}</span>
            <button
              type="button"
              className="button button--small button--quiet"
              onClick={() => setRefused(null)}
            >
              Dismiss
            </button>
          </p>
        )}
        {run?.state === "PAUSED" && (
          <p className="notice notice--wait">
            <Icon name="pause" />
            <span className="notice__text">
              <b>Paused.</b> The simulated patients are waiting and the clinic's clock stands still.
              A live participant can join now.
            </span>
          </p>
        )}
        {(run?.state === "FAILED" || run?.state === "INTERRUPTED") && (
          <p className="notice notice--alarm">
            <Icon name="urgent" />
            <span className="notice__text">
              {run.state === "FAILED"
                ? "The outreach stopped with an error."
                : "The outreach was stopped by a restart of the app."}{" "}
              What it did until then is on the sheet. Reset the demo to run it again.
            </span>
          </p>
        )}
        {quietHours && !run && (
          <p className="notice notice--wait">
            <Icon name="clock" />
            <span className="notice__text">
              <b>Quiet hours.</b> On the clinic's clock it is too late or too early to contact
              anyone, so the outreach did not start. Try again when the quiet hours are over.
            </span>
          </p>
        )}

        <LedgerRow ledger={ledger} started={run !== null} />

        <div className="workspace">
          <DaySheet
            cards={cards}
            canOpen={(card) =>
              card.patient_name !== null ||
              card.can_release_test === true ||
              conversationFor(card) !== undefined
            }
            onOpen={(slotId) => setOpen({ slotId })}
            onReleaseTest={(card) => setAsk({ what: "release", card })}
          />
          <Queue
            escalations={escalations}
            conversations={conversations}
            activity={activity}
            busy={busy?.what === "slip" ? busy : null}
            locked={locked}
            onOpen={(conversationId) => setOpen({ conversationId })}
            onResolve={(escalationId, resume) =>
              void act(
                { what: "slip", escalationId, doing: resume ? "hand-back" : "resolve" },
                () => coordinator.resolve(escalationId, resume),
                () => "That could not be resolved. Nothing changed.",
              )
            }
            onApproveCancellation={(escalationId) =>
              void act(
                { what: "slip", escalationId, doing: "cancel" },
                () => coordinator.approveCancellation(escalationId),
                (error) =>
                  error?.status === 422
                    ? "The visit could not be cancelled: the rules of the clinic refused it. Nothing changed."
                    : "The cancellation could not be approved. Nothing changed.",
              )
            }
          />
        </div>
      </main>

      {showJoin && (
        <JoinPanel
          used={status.live_join.used}
          max={status.live_join.max}
          onClose={() => setShowJoin(false)}
        />
      )}

      {shown && (
        <VisitDrawer
          key={shown.key}
          card={shown.card}
          pair={(shown.card && pairOf(shown.card)) ?? null}
          conversationId={shown.conversationId}
          row={shown.row}
          refreshKey={activity[0]?.seq ?? 0}
          locked={locked}
          onReleaseTest={(card) => setAsk({ what: "release", card })}
          onClose={() => setOpen(null)}
        />
      )}

      {ask?.what === "reset" && (
        <ConfirmDialog
          title="Reset the demo?"
          yes="Reset the demo"
          no="Keep this day"
          danger
          onYes={() => {
            setAsk(null);
            void reset();
          }}
          onNo={() => setAsk(null)}
        >
          <p>
            The run, every conversation and every booking made in it are cleared, and the day starts
            again. Chat links that were given out stop working.
          </p>
        </ConfirmDialog>
      )}

      {ask?.what === "release" && (
        <ConfirmDialog
          title="No breathing test needed?"
          yes="Give up the test"
          no="Keep the test"
          onYes={() => {
            const { card } = ask;
            setAsk(null);
            void releaseTest(card);
          }}
          onNo={() => setAsk(null)}
        >
          <p>{releaseWords(ask.card, pairOf(ask.card))}</p>
        </ConfirmDialog>
      )}
    </div>
  );
}

// What giving up the breathing test means for this card. Every case ends the same way: the
// time goes to the waitlist.
function releaseWords(card: Card, pair: Card | undefined): string {
  const visit = card.patient_name ? `the visit of ${card.patient_name}` : "the visit";
  if (isPairedTest(card)) {
    return `The breathing test at ${clockTime(card.start)} will be taken off ${visit}. Its time will be offered to the waitlist.`;
  }
  if (pair) {
    return `The breathing test at ${clockTime(pair.start)} in ${pair.resource} will be taken off ${visit}. Its time will be offered to the waitlist.`;
  }
  if (card.badges.includes("kept for visit")) {
    return `The time at ${clockTime(card.start)} is kept for a breathing test. It will be offered to the waitlist instead.`;
  }
  return `A time is kept for a breathing test after ${visit}. It will be offered to the waitlist instead.`;
}

// The clinic's own clock. The server says what time it is there, and the page counts on from
// that answer until the next one. While a run is paused the clock stands still.
function ClinicClock({ time, still }: { time: string; still: boolean }) {
  const [anchor, setAnchor] = useState(() => ({ time, at: Date.now() }));
  if (anchor.time !== time) setAnchor({ time, at: Date.now() });
  const [now, setNow] = useState(anchor.at);
  useEffect(() => {
    if (still) return;
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [still]);

  // The time is shown as the clinic's clock has it, whatever the reader's own time zone.
  const zone = /([+-])(\d\d):?(\d\d)$/.exec(anchor.time);
  const ahead = zone ? (zone[1] === "-" ? -1 : 1) * (Number(zone[2]) * 60 + Number(zone[3])) : 0;
  const exact = anchor.time.replace(/(\.\d{3})\d+/, "$1");
  const moment = Date.parse(zone || exact.endsWith("Z") ? exact : `${exact}Z`);
  const passed = still ? 0 : Math.max(now - anchor.at, 0);
  const there = Number.isNaN(moment)
    ? anchor.time
    : new Date(moment + passed + ahead * 60_000).toISOString();

  return (
    <p className="clock">
      <Icon name="clock" />
      <span className="clock__label">Clinic time</span>
      <span className="clock__now">
        <time className="clock__time" dateTime={there.slice(0, 19)}>
          {there.slice(11, 19)}
        </time>
        {shortDate(there.slice(0, 10))}
      </span>
    </p>
  );
}

type PatientsProps = {
  patients: Patients;
  runState: string | undefined;
  locked: boolean;
  onChoose: (choice: PatientsChoice) => void;
};

// Who plays the patients of the next run: one choice out of a few, side by side. A choice
// that cannot be taken says why in words next to the control.
function PatientsControl({ patients, runState, locked, onChoose }: PatientsProps) {
  const underWay = runState === "RUNNING" || runState === "PAUSED";
  const over = runState !== undefined && !underWay;
  const notes = [
    ...patients.choices
      .filter((choice) => !choice.available)
      .map((choice) => `${choice.label}: ${choice.why_not ?? "not available on this server"}.`),
    !patients.can_change &&
      (underWay ? "Fixed while a run is in progress." : "It cannot be changed now."),
    patients.can_change &&
      over &&
      'For the next run. One run per reset, so it starts after "Reset the demo".',
  ].filter((note): note is string => Boolean(note));

  return (
    <div
      className="patients"
      role="radiogroup"
      aria-labelledby="patients-label"
      aria-describedby={notes.length > 0 ? "patients-notes" : undefined}
    >
      <span className="patients__label" id="patients-label">
        Patients
      </span>
      <span className="segmented">
        {patients.choices.map((choice) => (
          <label key={choice.value} className="segmented__option">
            <input
              type="radio"
              name="patients"
              value={choice.value}
              checked={patients.choice === choice.value}
              disabled={locked || !patients.can_change || !choice.available}
              onChange={() => onChoose(choice.value)}
            />
            <Icon name="check" />
            {choice.label}
          </label>
        ))}
      </span>
      {notes.length > 0 && (
        <span className="patients__note" id="patients-notes">
          {notes.join(" ")}
        </span>
      )}
    </div>
  );
}
