import { useEffect, useRef, useState, type CSSProperties } from "react";

import type { Card } from "../api";
import { Icon } from "../Icon";
import { FAMILY_WORDS, badgeWords, clockTime, slotType, stateWords } from "../words";

// How long a slot stays marked after its state changed.
const STAMP_MS = 1200;

function minutesOfDay(iso: string): number {
  return Number(iso.slice(11, 13)) * 60 + Number(iso.slice(14, 16));
}

// A breathing test that is booked with a visit, as opposed to the visit itself.
export function isPairedTest(card: Card): boolean {
  return card.badges.includes("with visit");
}

// What ties a card to its other half, in a few words: the test's time on the visit, and
// the visit's time on the test.
function pairWords(card: Card, pair: Card | undefined): string | null {
  if (!card.paired_slot_id) return null;
  if (isPairedTest(card)) return pair ? `With the ${clockTime(pair.start)} visit` : "With a visit";
  return pair ? `Test ${clockTime(pair.start)}` : "Test booked";
}

type Props = {
  cards: Card[];
  // True if the visit panel has something to show for this card.
  canOpen: (card: Card) => boolean;
  onOpen: (slotId: string) => void;
  onReleaseTest: (card: Card) => void;
};

// The clinic's day sheet: time runs down the page, one column per clinician or room, and
// every slot sits where it falls in the day at the height of its length. Positions are
// shares of the day, so the sheet fills the room it is given.
export function DaySheet({ cards, canOpen, onOpen, onReleaseTest }: Props) {
  // Which slots changed state since the last look, so only those are marked.
  const lastState = useRef(new Map<string, string>());
  const timers = useRef(new Set<number>());
  const [stamped, setStamped] = useState<ReadonlySet<string>>(new Set());

  useEffect(() => {
    const changed = cards
      .filter((card) => {
        const before = lastState.current.get(card.slot_id);
        return before !== undefined && before !== card.state;
      })
      .map((card) => card.slot_id);
    lastState.current = new Map(cards.map((card) => [card.slot_id, card.state]));
    if (changed.length === 0) return;
    setStamped((before) => new Set([...before, ...changed]));
    const timer = window.setTimeout(() => {
      timers.current.delete(timer);
      setStamped((before) => new Set([...before].filter((slotId) => !changed.includes(slotId))));
    }, STAMP_MS);
    timers.current.add(timer);
  }, [cards]);

  useEffect(() => {
    const pending = timers.current;
    return () => {
      for (const timer of pending) window.clearTimeout(timer);
    };
  }, []);

  if (cards.length === 0) {
    return (
      <section className="panel sheet sheet--empty" aria-labelledby="sheet-title">
        <header className="panel__head">
          <h2 className="panel__title" id="sheet-title">
            Day sheet
          </h2>
        </header>
        <p className="empty">
          <Icon name="info" />
          There are no slots on this day.
        </p>
      </section>
    );
  }

  const bySlot = new Map(cards.map((card) => [card.slot_id, card]));
  const resources = [...new Set(cards.map((card) => card.resource))].sort();
  const dayStart = Math.floor(Math.min(...cards.map((card) => minutesOfDay(card.start))) / 60) * 60;
  const dayEnd = Math.ceil(Math.max(...cards.map((card) => minutesOfDay(card.end))) / 60) * 60;
  const minutes = Math.max(dayEnd - dayStart, 60);
  const hours = Array.from({ length: minutes / 60 + 1 }, (_, i) => dayStart + i * 60);
  const share = (length: number) => `${(length / minutes) * 100}%`;

  const anyPair = cards.some((card) => card.paired_slot_id);
  const anyToArrange = cards.some((card) => card.badges.includes("test to arrange"));
  const anyKept = cards.some((card) => card.badges.includes("kept for visit"));

  return (
    <section className="panel sheet" aria-labelledby="sheet-title">
      <header className="panel__head">
        <h2 className="panel__title" id="sheet-title">
          Day sheet
        </h2>
        <ul className="legend" aria-label="What the colours and the marks mean">
          {FAMILY_WORDS.map(({ family, label }) => (
            <li key={family} className="legend__item">
              <span className={`legend__swatch legend__swatch--${family}`} />
              {label}
            </li>
          ))}
          {anyPair && (
            <li className="legend__item">
              <Icon name="link" />
              Breathing test booked with a visit
            </li>
          )}
          {anyKept && (
            <li className="legend__item">
              <Icon name="lock" />
              Kept for a visit
            </li>
          )}
          {anyToArrange && (
            <li className="legend__item">
              <Icon name="flag" />
              Test to arrange
            </li>
          )}
        </ul>
      </header>

      <div className="sheet__scroll">
        <div className="sheet__grid" style={{ "--minutes": minutes } as CSSProperties}>
          <div className="sheet__head">
            <span className="sheet__corner" />
            {resources.map((resource) => (
              <h3 key={resource} className="sheet__resource">
                {resource}
              </h3>
            ))}
          </div>
          <div className="sheet__body">
            <div className="sheet__hours" aria-hidden="true">
              {hours.map((minute) => (
                <span
                  key={minute}
                  className="sheet__hour"
                  style={{ top: share(minute - dayStart) }}
                >
                  {String(minute / 60).padStart(2, "0")}:00
                </span>
              ))}
            </div>
            {resources.map((resource) => (
              <div key={resource} className="sheet__column" role="group" aria-label={resource}>
                {hours.map((minute) => (
                  <span
                    key={minute}
                    className="sheet__rule"
                    style={{ top: share(minute - dayStart) }}
                  />
                ))}
                {cards
                  .filter((card) => card.resource === resource)
                  .map((card) => (
                    <Slot
                      key={card.slot_id}
                      card={card}
                      pair={card.paired_slot_id ? bySlot.get(card.paired_slot_id) : undefined}
                      top={share(minutesOfDay(card.start) - dayStart)}
                      height={share(minutesOfDay(card.end) - minutesOfDay(card.start))}
                      stamped={stamped.has(card.slot_id)}
                      openable={canOpen(card)}
                      onOpen={onOpen}
                      onReleaseTest={onReleaseTest}
                    />
                  ))}
              </div>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
}

type SlotProps = {
  card: Card;
  pair: Card | undefined;
  top: string;
  height: string;
  stamped: boolean;
  openable: boolean;
  onOpen: (slotId: string) => void;
  onReleaseTest: (card: Card) => void;
};

// One slot. Its state is an icon and a word. The colour only says which family the state
// belongs to. A card that is one line high shows the time, the name and the state, and the
// flag of a mark that asks a person to do something. A higher one also shows the other
// marks and the type of visit.
function Slot({ card, pair, top, height, stamped, openable, onOpen, onReleaseTest }: SlotProps) {
  const words = stateWords(card.state, card.badges);
  const kept = card.badges.includes("kept for visit");
  const type = slotType(card.type);
  const tie = pairWords(card, pair);
  const toArrange = card.badges.includes("test to arrange");
  // A mark that the card already shows in another way is not shown twice.
  const marks = card.badges.filter(
    (badge) =>
      badge !== "test to arrange" &&
      badge !== "kept for visit" &&
      !(badge === "with visit" && tie !== null),
  );
  const classes = [
    "slot",
    `slot--${words.family}`,
    `slot--${card.state.toLowerCase()}`,
    kept ? "slot--kept" : "",
    stamped ? "slot--stamped" : "",
  ]
    .filter(Boolean)
    .join(" ");
  const who = card.patient_name ?? type;
  const inFull = [
    `${clockTime(card.start)} to ${clockTime(card.end)}`,
    who,
    words.label,
    card.patient_name ? type : null,
    tie,
    toArrange ? badgeWords("test to arrange").label : null,
    ...marks.map((badge) => badgeWords(badge).label),
  ]
    .filter(Boolean)
    .join(". ");

  const body = (
    <span className="slot__in">
      <span className="slot__time">{clockTime(card.start)}</span>
      <span className="slot__who">{who}</span>
      <span className="slot__state">
        <Icon name={words.icon} className={card.state === "VIDEO" ? "video-mark" : undefined} />
        <span className="slot__label">{words.label}</span>
        <span className="slot__short" aria-hidden="true">
          {words.short}
        </span>
      </span>
      <span className="slot__meta">
        {toArrange && (
          <span className="badge badge--attention">
            <Icon name="flag" />
            <span className="badge__words">{badgeWords("test to arrange").label}</span>
          </span>
        )}
        {tie && (
          <span className="slot__pair">
            <Icon name="link" />
            {tie}
          </span>
        )}
        {marks.map((badge) => (
          <span key={badge} className="badge">
            {badgeWords(badge).label}
          </span>
        ))}
        {card.patient_name && <span className="slot__type">{type}</span>}
      </span>
    </span>
  );

  const release = card.can_release_test === true;
  return (
    <div className={release ? "cell cell--act" : "cell"} style={{ top, height }}>
      {openable ? (
        <button
          type="button"
          className={classes}
          title={inFull}
          onClick={() => onOpen(card.slot_id)}
        >
          {body}
        </button>
      ) : (
        <div className={classes} title={inFull}>
          {body}
        </div>
      )}
      {release && (
        // Beside the card and never inside it: a button cannot hold another button.
        <button
          type="button"
          className="cell__act"
          title="No breathing test needed"
          aria-label={`No breathing test needed, ${clockTime(card.start)} ${who}`}
          onClick={() => onReleaseTest(card)}
        >
          <Icon name="link-off" />
        </button>
      )}
    </div>
  );
}
