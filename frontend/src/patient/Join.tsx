import { useState, type FormEvent } from "react";

import { ApiError, joinDemo, type Joined } from "../api";
import { Icon } from "../Icon";

function readable(isoDate: string): string {
  return new Date(`${isoDate}T12:00:00`).toLocaleDateString("en-GB", {
    day: "numeric",
    month: "long",
    year: "numeric",
  });
}

// Where a live participant becomes one of the clinic's made-up patients.
export function Join() {
  const code = new URLSearchParams(window.location.search).get("code") ?? "";
  const [name, setName] = useState("");
  const [joined, setJoined] = useState<Joined | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (busy) return;
    setBusy(true);
    setProblem(null);
    try {
      setJoined(await joinDemo(code, name));
    } catch (error) {
      const refused = error instanceof ApiError ? error.code : "";
      setProblem(
        refused === "NO_PLACES_LEFT"
          ? "All the places are taken. Watch the main screen instead."
          : refused === "BAD_JOIN_CODE"
            ? "This join link is not valid. Ask the presenter for the current one."
            : "That did not go through. Check your connection and try again.",
      );
    } finally {
      setBusy(false);
    }
  };

  if (joined) {
    return (
      <main className="join">
        <h1 className="join__title">You are in, {joined.first_name}</h1>
        <p>
          You are now a made-up patient with an appointment tomorrow. The clinic's assistant is
          about to ask you to confirm who you are.
        </p>
        <div className="join__birthday">
          <p className="join__label">Your date of birth for this demo</p>
          <p className="join__date">{readable(joined.date_of_birth)}</p>
        </div>
        <p>Keep it to hand. Or enter a wrong one twice, and see what the assistant does.</p>
        <a
          className="button button--primary button--touch button--wide"
          href={`/chat#${joined.token}`}
        >
          <Icon name="chat" />
          Open my chat
        </a>
      </main>
    );
  }

  return (
    <main className="join">
      <h1 className="join__title">Join the demo as a patient</h1>
      <p>
        You will get a made-up appointment and a chat with the clinic's assistant. Everything here
        is synthetic, so please do not type real personal details.
      </p>
      <form className="join__form" onSubmit={submit}>
        <div className="field">
          <label className="field__label" htmlFor="first-name">
            First name (optional)
          </label>
          <input
            id="first-name"
            className="field__input"
            value={name}
            maxLength={20}
            autoComplete="given-name"
            enterKeyHint="go"
            aria-describedby="first-name-hint"
            onChange={(event) => setName(event.target.value)}
          />
          <p className="field__hint" id="first-name-hint">
            One word, letters only. It is shown on the clinic's screen. Without one you are called
            Guest.
          </p>
        </div>
        {problem && (
          <p className="problem" role="alert">
            <Icon name="urgent" />
            <span className="problem__text">{problem}</span>
          </p>
        )}
        <button className="button button--primary button--touch button--wide" disabled={busy}>
          {busy ? "Joining…" : "Join"}
        </button>
      </form>
    </main>
  );
}
