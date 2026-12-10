import { useEffect, useMemo, useRef, useState, type FormEvent } from "react";

import { ApiError, patientApi, type Message, type PatientView } from "../api";
import { Icon } from "../Icon";
import { clockTime, slotType, visitWhen } from "../words";

const CHOICE_WORDS: Record<string, string> = {
  show_earlier: "Show me earlier times",
  book_anyway: "Book it anyway",
};
const MONTHS = [
  "January",
  "February",
  "March",
  "April",
  "May",
  "June",
  "July",
  "August",
  "September",
  "October",
  "November",
  "December",
];
const THIS_YEAR = new Date().getFullYear();
const YEARS = Array.from({ length: 100 }, (_, index) => THIS_YEAR - 6 - index);

// Three short lists are quicker on a phone than a calendar that opens on today's date.
function asDate(day: string, month: string, year: string): string | null {
  if (!day || !month || !year) return null;
  const date = new Date(Date.UTC(Number(year), Number(month) - 1, Number(day)));
  if (date.getUTCDate() !== Number(day)) return null; // 31 February and the like
  return `${year}-${month.padStart(2, "0")}-${day.padStart(2, "0")}`;
}

// A patient's chat. The link carries a token in its fragment (/chat#token), which the
// browser never sends to a server. The token only ever travels in a request header.
export function Chat() {
  const token = window.location.hash.slice(1);
  const api = useMemo(() => patientApi(token), [token]);
  const [view, setView] = useState<PatientView | null>(null);
  const [clinic, setClinic] = useState("");
  const [messages, setMessages] = useState<Message[]>([]);
  const [draft, setDraft] = useState("");
  const [born, setBorn] = useState({ day: "", month: "", year: "" });
  const [bornError, setBornError] = useState<string | null>(null);
  const birthday = asDate(born.day, born.month, born.year);
  const [waiting, setWaiting] = useState(false);
  const [sent, setSent] = useState<string | null>(null);
  // The answer the patient tapped, and the set of buttons it came from. One tap is one
  // answer: the rest of that set is switched off until the assistant offers another set
  // or the patient writes words of their own.
  const [tapped, setTapped] = useState<{ set: string; text: string } | null>(null);
  const [expired, setExpired] = useState(token.length === 0);
  const [problem, setProblem] = useState<string | null>(null);
  const lastSeq = useRef(0);
  const inFlight = useRef(false);
  const end = useRef<HTMLDivElement>(null);
  const box = useRef<HTMLInputElement>(null);
  const dayList = useRef<HTMLSelectElement>(null);

  const absorb = (next: PatientView) => {
    setView(next);
    if (next.clinic_name) setClinic(next.clinic_name);
    if (next.messages.length === 0) return;
    lastSeq.current = Math.max(lastSeq.current, ...next.messages.map((message) => message.seq));
    setMessages((before) => {
      const known = new Set(before.map((message) => message.seq));
      return [...before, ...next.messages.filter((message) => !known.has(message.seq))];
    });
  };

  const refuse = (error: unknown) => {
    if (error instanceof ApiError && error.status === 401) setExpired(true);
    else if (error instanceof ApiError && error.status === 429)
      setProblem("That was a lot of messages. Wait a minute, then try again.");
    else if (error instanceof ApiError && error.code === "MESSAGE_TOO_LONG")
      setProblem("That message is too long. Shorten it and send it again.");
    else setProblem("That did not go through. Check your connection and try again.");
  };

  // Load once, then look for new messages every 1.5 seconds (a coordinator may answer later).
  useEffect(() => {
    if (expired) return;
    api.conversation().then(absorb).catch(refuse);
    const timer = window.setInterval(() => {
      if (!inFlight.current) api.messages(lastSeq.current).then(absorb).catch(refuse);
    }, 1500);
    return () => window.clearInterval(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [api, expired]);

  // The buttons under the last message change with the conversation. This names the set.
  const replyKey = (view?.suggestions ?? []).map((reply) => reply.text).join("|");
  useEffect(() => {
    end.current?.scrollIntoView({ block: "end" });
  }, [messages.length, view?.pending_card?.kind, replyKey, waiting, problem, bornError]);
  useEffect(() => {
    // Another set of answers is another question: all of it can be tapped.
    if (tapped && !waiting && tapped.set !== replyKey) setTapped(null);
  }, [tapped, waiting, replyKey]);

  // Resolves to the server's answer, or to null if the action did not go through.
  const act = async (action: () => Promise<PatientView>) => {
    inFlight.current = true;
    setWaiting(true);
    setProblem(null);
    try {
      const next = await action();
      absorb(next);
      return next;
    } catch (error) {
      refuse(error);
      return null;
    } finally {
      inFlight.current = false;
      setWaiting(false);
    }
  };

  // A typed message and a tapped answer go the same way: as the patient's words.
  const deliver = (text: string, typed: boolean) => {
    if (!text || waiting) return;
    if (typed) setDraft("");
    setTapped(typed ? null : { set: replyKey, text });
    // The answer can take seconds. Show the patient's own words at once, not when it arrives.
    setSent(text);
    void act(() => api.send(text)).then((answer) => {
      setSent(null);
      if (answer) return;
      // What did not go through can be sent again: a typed message goes back into the box,
      // and a tapped answer gives its buttons back.
      if (typed) setDraft(text);
      else setTapped(null);
    });
  };

  const send = (event: FormEvent) => {
    event.preventDefault();
    // The box keeps the focus, so the phone's keyboard stays up for the next message.
    box.current?.focus();
    deliver(draft.trim(), true);
  };

  // The button stays in use, so the form can say what is missing. The answer is checked by
  // the clinic's system: a date that does not match leaves the form open for one more try.
  const confirmBirthday = async (event: FormEvent) => {
    event.preventDefault();
    if (waiting) return;
    if (!birthday) {
      setBornError(
        born.day && born.month && born.year
          ? "That date does not exist. Check the day and the month."
          : "Choose the day, the month and the year you were born.",
      );
      dayList.current?.focus();
      return;
    }
    setBornError(null);
    const answer = await act(() => api.identity(birthday));
    if (answer?.status === "ACTIVE" && answer.pending_card?.kind === "IDENTITY_FORM") {
      setBornError("That date did not match our records. Check it and try once more.");
    }
  };
  const choose = (part: "day" | "month" | "year", value: string) => {
    setBorn({ ...born, [part]: value });
    setBornError(null); // the reader is correcting it
  };

  if (expired) {
    return (
      <main className="chat chat--ended">
        <h1 className="chat__clinic">This link no longer works</h1>
        <p>Chat links last one day, and stop working when the demo is reset. Ask for a new one.</p>
      </main>
    );
  }
  if (!view) {
    return (
      <main className="chat" aria-busy="true">
        <p className="loading" role="status">
          <Icon name="spinner" className="icon--spin" />
          {problem ?? "Opening your chat."}
        </p>
      </main>
    );
  }

  const card = view.pending_card;
  const open = view.status === "ACTIVE";
  const offered = open && !card ? (view.suggestions ?? []) : [];
  const answered = tapped !== null && tapped.set === replyKey;
  // While a message is on its way the buttons go, unless the message was one of them:
  // then they stay in view, with the tapped one marked and nothing left to tap.
  const replies = waiting && !answered ? [] : offered;
  const visit = view.visit;
  const byVideo = visit?.modality === "VIDEO";
  const cancelled = visit?.status === "CANCELLED";
  const impossible = Boolean(born.day && born.month && born.year) && !birthday;
  const bornProblem =
    bornError ?? (impossible ? "That date does not exist. Check the day and the month." : null);
  return (
    <main className="chat" dir={view.language === "ar" ? "rtl" : "ltr"} lang={view.language}>
      <header className="chat__head">
        <h1 className="chat__clinic">{clinic || "Clinic"}</h1>
        <p className="chat__sub">Appointment assistant. Everything in this demo is synthetic.</p>
        {visit && (
          <p
            className={`visit ${byVideo ? "visit--video" : ""} ${cancelled ? "visit--cancelled" : ""}`}
            aria-live="polite"
          >
            <span className="visit__label">Your visit</span>
            <span className="visit__how" key={visit.modality + visit.status}>
              {cancelled ? (
                <>
                  <Icon name="close" />
                  Cancelled
                </>
              ) : byVideo ? (
                <>
                  <Icon name="video" />
                  Video visit
                </>
              ) : (
                <>
                  <Icon name="pin" />
                  In person
                </>
              )}
            </span>
            <span className="visit__what">
              {slotType(visit.type)}, {visitWhen(visit.start)}
            </span>
            {visit.test_start && (
              <span className="visit__test">
                <Icon name="clock" />
                {visit.test_start.slice(0, 10) === visit.start.slice(0, 10)
                  ? `Breathing test at ${clockTime(visit.test_start)}`
                  : `Breathing test on ${visitWhen(visit.test_start)}`}
              </span>
            )}
          </p>
        )}
      </header>

      <div className="chat__scroll">
        <ol className="chat__messages" aria-live="polite">
          {messages.map((message) => (
            <li key={message.seq} className={`bubble bubble--${message.role}`}>
              {message.role === "clinic" ? (
                <span className="bubble__from">
                  <Icon name="info" />
                  From the clinic
                </span>
              ) : (
                <span className="sr-only">
                  {message.role === "patient" ? "You: " : "Assistant: "}
                </span>
              )}
              <p dir="auto">{message.text}</p>
            </li>
          ))}
          {waiting && sent && (
            <li key="sending" className="bubble bubble--patient">
              <span className="sr-only">You: </span>
              <p dir="auto">{sent}</p>
            </li>
          )}
          {waiting && (
            <li key="replying" className="bubble bubble--agent bubble--typing">
              <span className="bubble__dots" aria-hidden="true">
                <span />
                <span />
                <span />
              </span>
              The assistant is replying
            </li>
          )}
        </ol>

        {open && card?.kind === "IDENTITY_FORM" && (
          <form className="card" onSubmit={confirmBirthday} noValidate>
            <h2 className="card__title">
              <Icon name="lock" />
              Confirm it is you
            </h2>
            <p className="card__text">
              Your date of birth is checked by the clinic's system. The assistant never sees it.
            </p>
            <fieldset className="born" aria-describedby={bornProblem ? "born-error" : undefined}>
              <legend>Date of birth</legend>
              <label className="born__part">
                Day
                <select
                  ref={dayList}
                  className="field__input"
                  aria-label="Day"
                  aria-invalid={bornProblem ? true : undefined}
                  value={born.day}
                  onChange={(event) => choose("day", event.target.value)}
                >
                  <option value="">Day</option>
                  {Array.from({ length: 31 }, (_, index) => (
                    <option key={index}>{index + 1}</option>
                  ))}
                </select>
              </label>
              <label className="born__part born__part--month">
                Month
                <select
                  className="field__input"
                  aria-label="Month"
                  aria-invalid={bornProblem ? true : undefined}
                  value={born.month}
                  onChange={(event) => choose("month", event.target.value)}
                >
                  <option value="">Month</option>
                  {MONTHS.map((name, index) => (
                    <option key={name} value={index + 1}>
                      {name}
                    </option>
                  ))}
                </select>
              </label>
              <label className="born__part">
                Year
                <select
                  className="field__input"
                  aria-label="Year"
                  aria-invalid={bornProblem ? true : undefined}
                  value={born.year}
                  onChange={(event) => choose("year", event.target.value)}
                >
                  <option value="">Year</option>
                  {YEARS.map((year) => (
                    <option key={year}>{year}</option>
                  ))}
                </select>
              </label>
            </fieldset>
            {bornProblem && (
              <p className="field__error" id="born-error" role="alert">
                <Icon name="urgent" />
                {bornProblem}
              </p>
            )}
            <button
              className="button button--primary button--touch button--wide"
              disabled={waiting}
            >
              {waiting ? "Checking…" : "Confirm"}
            </button>
          </form>
        )}

        {open && card?.kind === "WARNING" && (
          <div className="card card--warning" role="group" aria-labelledby="warning-title">
            <h2 className="card__title" id="warning-title">
              <Icon name="alert" />A note from the clinic
            </h2>
            <p className="card__text" dir="auto">
              {card.text}
            </p>
            <div className="card__choices">
              {Object.keys(CHOICE_WORDS)
                .filter((choice) => card.choices.includes(choice))
                .map((choice) => (
                  <button
                    key={choice}
                    type="button"
                    className={`button button--touch button--wide ${choice === "show_earlier" ? "button--primary" : ""}`}
                    disabled={waiting}
                    onClick={() => void act(() => api.acknowledge(choice))}
                  >
                    {CHOICE_WORDS[choice] ?? choice}
                  </button>
                ))}
            </div>
          </div>
        )}

        {replies.length > 0 && (
          <div className="replies" role="group" aria-labelledby="replies-hint">
            <p className="replies__hint" id="replies-hint">
              {!answered
                ? "Tap an answer, or write your own below."
                : waiting
                  ? "You chose the marked answer."
                  : "You chose the marked answer. Tap it again, or write your own below."}
            </p>
            {replies.map((reply) => {
              const chosen = answered && tapped?.text === reply.text;
              return (
                <button
                  key={reply.text}
                  type="button"
                  className={`button button--touch reply ${chosen ? "reply--chosen" : ""}`}
                  aria-pressed={answered ? chosen : undefined}
                  disabled={waiting || (answered && !chosen)}
                  onClick={() => deliver(reply.text, false)}
                >
                  {chosen && <Icon name="check" />}
                  {reply.label}
                </button>
              );
            })}
          </div>
        )}

        {problem && (
          <p className="problem" role="alert">
            <Icon name="urgent" />
            <span className="problem__text">{problem}</span>
          </p>
        )}

        {view.status === "PAUSED_FOR_HUMAN" && (
          <p className="chat__closed">
            <Icon name="person" />A member of the clinic team will reply here.
          </p>
        )}
        {view.status === "CLOSED" && (
          <p className="chat__closed">
            <Icon name="check" />
            This conversation has ended.
          </p>
        )}
        <div ref={end} />
      </div>

      {open && (
        <form className="composer" onSubmit={send}>
          <label className="sr-only" htmlFor="message">
            Message
          </label>
          <input
            id="message"
            ref={box}
            className="composer__input"
            value={draft}
            maxLength={1000}
            autoComplete="off"
            enterKeyHint="send"
            placeholder={card ? "Answer the card above first" : "Write a message"}
            onChange={(event) => setDraft(event.target.value)}
            onKeyDown={(event) => {
              // Enter also ends a word that is still being put together from several keys,
              // as in Arabic or Japanese. That Enter is not a "send".
              if (event.key === "Enter" && event.nativeEvent.isComposing) event.preventDefault();
            }}
          />
          <button className="button button--primary button--touch" disabled={waiting}>
            <Icon name="send" />
            Send
          </button>
        </form>
      )}
    </main>
  );
}
