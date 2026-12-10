import { useRef, useState, type FormEvent } from "react";

import { ApiError, coordinator } from "../api";
import { Icon } from "../Icon";

export function Login({ onLoggedIn }: { onLoggedIn: () => void }) {
  const [key, setKey] = useState("");
  const [problem, setProblem] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const field = useRef<HTMLInputElement>(null);

  // The button stays in use, so the form can say what is missing. A button that is switched
  // off says nothing.
  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (busy) return;
    if (key.length === 0) {
      setProblem("Enter the coordinator key.");
      field.current?.focus();
      return;
    }
    setBusy(true);
    setProblem(null);
    try {
      await coordinator.login(key);
      onLoggedIn();
    } catch (error) {
      const tooMany = error instanceof ApiError && error.status === 429;
      const refused = error instanceof ApiError && error.status === 401;
      setProblem(
        tooMany
          ? "Too many attempts. Wait a minute, then try again."
          : refused
            ? "That key was not accepted. Check it and try again."
            : "The server did not answer. Check that it is running, then try again.",
      );
      field.current?.focus();
    } finally {
      setBusy(false);
    }
  };

  return (
    <main className="login">
      <form className="login__form" onSubmit={submit} noValidate>
        <h1 className="wordmark">
          Hadir <span lang="ar">حاضر</span>
        </h1>
        <p className="login__lead">The coordinator's view of tomorrow's clinic.</p>
        <div className="field">
          <label className="field__label" htmlFor="coordinator-key">
            Coordinator key
          </label>
          <input
            id="coordinator-key"
            ref={field}
            className="field__input"
            type="password"
            autoComplete="current-password"
            autoFocus
            value={key}
            aria-invalid={problem ? true : undefined}
            aria-describedby={problem ? "coordinator-key-error" : undefined}
            onChange={(event) => {
              setKey(event.target.value);
              setProblem(null);
            }}
          />
          {problem && (
            <p className="field__error" id="coordinator-key-error" role="alert">
              <Icon name="urgent" />
              {problem}
            </p>
          )}
        </div>
        <button className="button button--primary" disabled={busy}>
          {busy ? "Logging in…" : "Log in"}
        </button>
      </form>
    </main>
  );
}
