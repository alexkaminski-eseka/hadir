import { useEffect, useRef, useState } from "react";

import type { ClinicEvent, ConversationRow, Escalation } from "../api";
import { Icon } from "../Icon";
import { actorWords, categoryWords, clockSeconds, clockTime, eventWords } from "../words";

type Props = {
  escalations: Escalation[];
  conversations: ConversationRow[];
  activity: ClinicEvent[];
  // The slip whose button is at work now, with what it is doing, or null.
  busy: { escalationId: string; doing: "resolve" | "hand-back" | "cancel" } | null;
  // True while anything on the console is at work: no second action starts meanwhile.
  locked: boolean;
  onOpen: (conversationId: string) => void;
  onResolve: (escalationId: string, resumeConversation: boolean) => void;
  onApproveCancellation: (escalationId: string) => void;
};

// Events that are bookkeeping, not news. They would drown the ones a coordinator cares about.
const QUIET_EVENTS = new Set(["AppointmentScored", "DetailsDisclosed", "DayLoaded"]);

// The rail beside the day sheet: what needs a person, above what is happening now.
export function Queue({
  escalations,
  conversations,
  activity,
  busy,
  locked,
  onOpen,
  onResolve,
  onApproveCancellation,
}: Props) {
  const urgentFirst = [...escalations].sort(
    (a, b) => Number(b.urgency === "URGENT") - Number(a.urgency === "URGENT"),
  );
  const urgent = escalations.filter((escalation) => escalation.urgency === "URGENT").length;
  const news = activity.filter((event) => !QUIET_EVENTS.has(event.type)).slice(0, 40);

  // A slip leaves the list once it is dealt with, and takes the focus with it if the focus
  // was on one of its buttons. Put the focus on the list's title, so the keyboard goes on
  // from here and not from the top of the page.
  const title = useRef<HTMLHeadingElement>(null);
  const count = escalations.length;
  const lastCount = useRef(count);
  useEffect(() => {
    if (count < lastCount.current && document.activeElement === document.body) {
      title.current?.focus();
    }
    lastCount.current = count;
  }, [count]);

  return (
    <aside className="rail" id="rail" tabIndex={-1} aria-label="Needs a person, and happening now">
      <section className="panel queue" aria-labelledby="queue-title">
        <header className="panel__head">
          <h2 className="panel__title" id="queue-title" ref={title} tabIndex={-1}>
            Needs a person
          </h2>
          <p className="panel__count" role="status">
            {count === 0 ? (
              "Nothing waiting"
            ) : (
              <>
                {count} waiting
                {urgent > 0 && (
                  <>
                    , <b>{urgent} urgent</b>
                  </>
                )}
              </>
            )}
          </p>
        </header>
        <div className="panel__body">
          {count === 0 ? (
            <p className="empty">
              <Icon name="check" />
              Nothing is waiting. Clinical questions, cancellations and anything the agent is unsure
              about will arrive here.
            </p>
          ) : (
            <ul className="slips">
              {urgentFirst.map((escalation) => (
                <Slip
                  key={escalation.escalation_id}
                  escalation={escalation}
                  conversation={conversations.find((row) => row.id === escalation.conversation_id)}
                  doing={busy?.escalationId === escalation.escalation_id ? busy.doing : null}
                  locked={locked}
                  onOpen={onOpen}
                  onResolve={onResolve}
                  onApproveCancellation={onApproveCancellation}
                />
              ))}
            </ul>
          )}
        </div>
      </section>

      <section className="panel activity-panel" aria-labelledby="activity-title">
        <header className="panel__head">
          <h2 className="panel__title" id="activity-title">
            Happening now
          </h2>
        </header>
        <div className="panel__body">
          {news.length === 0 ? (
            <p className="empty">
              <Icon name="clock" />
              Nothing new since this page was opened. Events appear here as they happen.
            </p>
          ) : (
            <ol className="activity">
              {news.map((event) => (
                <li key={event.seq} className="activity__item">
                  <time className="activity__time">{clockSeconds(event.at)}</time>
                  <span className="activity__what">{eventWords(event.type, event.payload)}</span>
                  <span className="activity__actor">{actorWords(event.actor)}</span>
                </li>
              ))}
            </ol>
          )}
        </div>
      </section>
    </aside>
  );
}

type SlipProps = {
  escalation: Escalation;
  conversation: ConversationRow | undefined;
  doing: "resolve" | "hand-back" | "cancel" | null;
  locked: boolean;
  onOpen: (conversationId: string) => void;
  onResolve: (escalationId: string, resumeConversation: boolean) => void;
  onApproveCancellation: (escalationId: string) => void;
};

// One matter that waits for a person. It has one filled button, the usual way to deal with
// it. Every other action is quiet. Cancelling a visit cannot be taken back, so it asks once
// more before it goes ahead.
function Slip({
  escalation,
  conversation,
  doing,
  locked,
  onOpen,
  onResolve,
  onApproveCancellation,
}: SlipProps) {
  const [asking, setAsking] = useState(false);
  const goBack = useRef<HTMLButtonElement>(null);
  const approve = useRef<HTMLButtonElement>(null);
  const wasAsking = useRef(false);
  useEffect(() => {
    // Into the question on the button that changes nothing, and back out to where it began.
    if (asking) goBack.current?.focus();
    else if (wasAsking.current) approve.current?.focus();
    wasAsking.current = asking;
  }, [asking]);

  const urgent = escalation.urgency === "URGENT";
  const paused = conversation?.status === "PAUSED_FOR_HUMAN";
  const stopped = paused && escalation.blocking !== false;
  const goesOn = conversation?.status === "ACTIVE" && escalation.blocking === false;
  const id = escalation.escalation_id;

  return (
    <li className={urgent ? "slip slip--urgent" : "slip"}>
      <h3 className="slip__what">
        {urgent && (
          <span className="slip__urgent">
            <Icon name="urgent" />
            Urgent
          </span>
        )}
        {categoryWords(escalation.category)}
        <time className="slip__when" dateTime={escalation.raised_at}>
          raised {clockTime(escalation.raised_at)}
        </time>
      </h3>
      <p className="slip__who">
        {escalation.patient_name}
        <a className="slip__phone" href={`tel:${escalation.patient_phone}`}>
          <Icon name="phone" />
          {escalation.patient_phone}
        </a>
      </p>
      <p className="slip__summary">{escalation.summary}</p>
      <p className="slip__next">{escalation.suggested_action}</p>
      {stopped && (
        <p className="slip__paused">
          <Icon name="pause" />
          The conversation is paused.
        </p>
      )}
      {goesOn && (
        <p className="slip__paused">
          <Icon name="chat" />
          The conversation goes on.
        </p>
      )}
      {asking ? (
        <div className="slip__actions" role="group" aria-label="Cancel the visit?">
          <p className="slip__confirm">Cancel this visit? It cannot be taken back.</p>
          <button
            type="button"
            className="button button--small button--primary button--danger"
            disabled={locked}
            onClick={() => onApproveCancellation(id)}
          >
            {doing === "cancel" ? "Cancelling…" : "Cancel the visit"}
          </button>
          <button
            type="button"
            className="button button--small"
            ref={goBack}
            onClick={() => setAsking(false)}
          >
            Go back
          </button>
        </div>
      ) : (
        <div className="slip__actions">
          <button
            type="button"
            className="button button--small button--primary"
            disabled={locked}
            onClick={() => onResolve(id, false)}
          >
            {doing === "resolve" ? "Resolving…" : "Resolve"}
          </button>
          {escalation.category === "IRREVERSIBLE_ACTION" && (
            <button
              type="button"
              className="button button--small button--danger"
              ref={approve}
              disabled={locked}
              onClick={() => setAsking(true)}
            >
              Approve cancellation
            </button>
          )}
          {/* Not after distress: a person deals with that, and the app refuses the hand-back. */}
          {stopped && escalation.category !== "DISTRESS" && (
            <button
              type="button"
              className="button button--small button--quiet"
              disabled={locked}
              onClick={() => onResolve(id, true)}
            >
              {doing === "hand-back" ? "Handing back…" : "Resolve and hand back to the agent"}
            </button>
          )}
          <button
            type="button"
            className="button button--small button--quiet"
            onClick={() => onOpen(escalation.conversation_id)}
          >
            Read the conversation
          </button>
        </div>
      )}
    </li>
  );
}
