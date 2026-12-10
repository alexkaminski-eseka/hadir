import { useEffect, useRef, useState } from "react";

import { coordinator, type Card, type ConversationRow, type Trace } from "../api";
import { Icon } from "../Icon";
import {
  actorWords,
  badgeWords,
  clockSeconds,
  clockTime,
  eventWords,
  outcomeWords,
  personaName,
  plainWords,
  slotType,
  stateWords,
} from "../words";
import { isPairedTest } from "./DaySheet";
import { useModal } from "./useModal";

const STATUS_WORDS: Record<string, string> = {
  ACTIVE: "Open",
  PAUSED_FOR_HUMAN: "Paused, waiting for a person",
  CLOSED: "Closed",
};
const SPEAKER: Record<string, string> = {
  patient: "Patient",
  agent: "Agent",
  clinic: "Clinic text",
  system: "Note to the agent",
};

type Props = {
  // The slot on the day sheet, if this was opened from one or the conversation has one.
  card: Card | null;
  // The other half, while a breathing test is booked with the visit.
  pair: Card | null;
  // The conversation about this visit, if there is one, and its row in the console's list.
  conversationId: string | null;
  row: ConversationRow | null;
  // Changes whenever something happened, so the conversation is read again.
  refreshKey: number;
  locked: boolean;
  onReleaseTest: (card: Card) => void;
  onClose: () => void;
};

// One visit in full, over the side of the console: what the sheet knows about it, and the
// conversation about it with every note and every event.
export function VisitDrawer({
  card,
  pair,
  conversationId,
  row,
  refreshKey,
  locked,
  onReleaseTest,
  onClose,
}: Props) {
  const [trace, setTrace] = useState<Trace | null>(null);
  const [missing, setMissing] = useState(false);
  const closeButton = useRef<HTMLButtonElement>(null);
  const panel = useModal<HTMLDivElement>({ onClose, first: closeButton });

  useEffect(() => {
    if (!conversationId) return;
    let current = true;
    coordinator
      .trace(conversationId)
      .then((loaded) => {
        if (!current) return;
        setTrace(loaded);
        setMissing(false);
      })
      .catch(() => current && setMissing(true));
    return () => {
      current = false;
    };
  }, [conversationId, refreshKey]);

  // The console's list is looked at again after every event, so it is the fresher of the two.
  const conversation = row ?? trace?.conversation ?? null;
  const name = card?.patient_name ?? conversation?.patient_name ?? null;
  const title = name ?? (card ? slotType(card.type) : "Conversation");
  const waiting = conversation?.open_escalations ?? 0;
  const language = trace?.conversation.language;

  return (
    <div className="drawer">
      <div className="drawer__scrim" onClick={onClose} />
      <div
        ref={panel}
        className="drawer__panel"
        role="dialog"
        aria-modal="true"
        aria-labelledby="drawer-title"
        tabIndex={-1}
      >
        <header className="drawer__head">
          <div>
            <h2 className="drawer__title" id="drawer-title">
              {title}
            </h2>
            {card && (
              <p className="drawer__meta">
                <span>{slotType(card.type)}</span>
                <span>
                  {clockTime(card.start)} to {clockTime(card.end)}
                </span>
                <span>{card.resource}</span>
              </p>
            )}
          </div>
          <button
            type="button"
            className="button button--small"
            ref={closeButton}
            onClick={onClose}
          >
            <Icon name="close" />
            Close
          </button>
        </header>

        <div className="drawer__scroll" tabIndex={0} role="group" aria-label="The visit in full">
          {card && (
            <VisitFacts card={card} pair={pair} locked={locked} onReleaseTest={onReleaseTest} />
          )}

          <section className="drawer__part" aria-labelledby="talk-title">
            <h3 className="drawer__section" id="talk-title">
              <Icon name="chat" />
              The conversation
            </h3>
            {!conversationId && (
              <p className="empty">
                <Icon name="info" />
                {name
                  ? "Nobody has written to this patient about this visit, so there is no conversation."
                  : "There is no conversation about this time."}
              </p>
            )}
            {conversation && (
              <p className="drawer__meta">
                <span>
                  {conversation.persona
                    ? `Simulated patient: ${personaName(conversation.persona)}`
                    : "Live participant"}
                </span>
                <span>
                  {conversation.outcome
                    ? outcomeWords(conversation.outcome)
                    : (STATUS_WORDS[conversation.status] ?? plainWords(conversation.status))}
                </span>
              </p>
            )}
            {waiting > 0 && (
              <p className="drawer__waiting">
                <Icon name="person" />
                Waiting for a person: {waiting} open
              </p>
            )}
            {conversationId && missing && (
              <p className="problem" role="alert">
                <Icon name="urgent" />
                <span className="problem__text">This conversation is no longer available.</span>
              </p>
            )}
            {conversationId && !trace && !missing && (
              <p className="empty" role="status">
                <Icon name="spinner" className="icon--spin" />
                Loading the conversation.
              </p>
            )}
            {trace && (
              <div className="drawer__body">
                <section aria-labelledby="said-title">
                  <h4 className="drawer__sub" id="said-title">
                    What was said
                  </h4>
                  {trace.messages.length === 0 ? (
                    <p className="empty">
                      <Icon name="info" />
                      Nothing has been said yet.
                    </p>
                  ) : (
                    <ol className="turns" dir={language === "ar" ? "auto" : undefined}>
                      {trace.messages.map((message) => (
                        <li key={message.seq} className={`turn turn--${message.role}`}>
                          <span className="turn__who">
                            {SPEAKER[message.role] ?? plainWords(message.role)}{" "}
                            <time>{clockTime(message.at)}</time>
                          </span>
                          <p className="turn__text" dir="auto">
                            {message.text}
                          </p>
                        </li>
                      ))}
                    </ol>
                  )}
                </section>
                <section aria-labelledby="events-title">
                  <h4 className="drawer__sub" id="events-title">
                    What the system recorded
                  </h4>
                  <ol className="events">
                    {trace.events.map((event) => (
                      <li key={event.seq} className="events__item">
                        <time className="events__time">{clockSeconds(event.at)}</time>
                        <span className="events__what">
                          {eventWords(event.type, event.payload)}
                        </span>
                        <span className="events__actor">{actorWords(event.actor)}</span>
                        <span className="events__detail">{detail(event.payload)}</span>
                      </li>
                    ))}
                  </ol>
                </section>
              </div>
            )}
          </section>
        </div>
      </div>
    </div>
  );
}

type FactsProps = {
  card: Card;
  pair: Card | null;
  locked: boolean;
  onReleaseTest: (card: Card) => void;
};

// What the day sheet knows about the visit, in full words. A card on the sheet may have had
// room for a time and a name only.
function VisitFacts({ card, pair, locked, onReleaseTest }: FactsProps) {
  const words = stateWords(card.state, card.badges);
  const isTest = isPairedTest(card);
  const kept = card.badges.includes("kept for visit");
  const marks = card.badges.filter((badge) => badge !== "kept for visit");
  const release = card.can_release_test === true;

  // What is known about a breathing test with this visit, in one sentence.
  let test: string | null = null;
  if (isTest) {
    test = pair
      ? `This breathing test is booked with the ${clockTime(pair.start)} visit with ${pair.resource}.`
      : "This breathing test is booked with a visit.";
  } else if (card.paired_slot_id) {
    test = pair
      ? `Booked with this visit: ${clockTime(pair.start)} to ${clockTime(pair.end)}, ${pair.resource}.`
      : "A breathing test is booked with this visit.";
  } else if (kept) {
    test = "This time is kept for a breathing test, for whoever takes the visit before it.";
  } else if (release) {
    test = "A time is kept for a breathing test after this visit. No test is booked.";
  }

  return (
    <section className="drawer__part" aria-labelledby="visit-title">
      <h3 className="drawer__section" id="visit-title">
        <Icon name="calendar" />
        {card.patient_name ? "The visit" : "The time"}
      </h3>
      <dl className="facts">
        <dt>State</dt>
        <dd>
          <span className={`chip chip--${words.family}`}>
            <Icon name={words.icon} />
            {words.label}
          </span>
        </dd>
        {marks.length > 0 && (
          <>
            <dt>Marks</dt>
            <dd>
              {marks.map((badge) => {
                const { label, meaning } = badgeWords(badge);
                return (
                  <span key={badge} className="facts__mark">
                    <b>{label}</b>
                    {meaning && <span className="facts__note">{meaning}</span>}
                  </span>
                );
              })}
            </dd>
          </>
        )}
        {(test || release) && (
          <>
            <dt>Breathing test</dt>
            <dd>
              {test}
              {release && (
                <span className="facts__actions">
                  <button
                    type="button"
                    className="button button--small"
                    disabled={locked}
                    onClick={() => onReleaseTest(card)}
                  >
                    <Icon name="link-off" />
                    No breathing test needed
                  </button>
                  <span className="facts__note">Its time is then offered to the waitlist.</span>
                </span>
              )}
            </dd>
          </>
        )}
      </dl>
    </section>
  );
}

// Payload fields that hold an internal id under another name.
const ID_FIELDS = new Set(["paired_with", "from_slot", "to_slot"]);

// The few payload fields worth a glance, without internal ids.
function detail(payload: Record<string, unknown>): string {
  return Object.entries(payload)
    .filter(
      ([key, value]) =>
        !key.endsWith("_id") && !ID_FIELDS.has(key) && value !== null && value !== "",
    )
    .map(
      ([key, value]) =>
        `${key.replaceAll("_", " ")}: ${Array.isArray(value) ? value.join(", ") : String(value)}`,
    )
    .join("; ");
}
