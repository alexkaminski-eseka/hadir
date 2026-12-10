import { useId, useRef, type ReactNode } from "react";

import { useModal } from "./useModal";

type Props = {
  title: string;
  children: ReactNode;
  // The words on the button that goes ahead, and on the one that does not.
  yes: string;
  no: string;
  // True if going ahead destroys something. The button is then red.
  danger?: boolean;
  busy?: boolean;
  onYes: () => void;
  onNo: () => void;
};

// A question before something that cannot be taken back. It opens with the focus on the
// button that changes nothing, so a stray Enter does no harm.
export function ConfirmDialog({ title, children, yes, no, danger, busy, onYes, onNo }: Props) {
  const safe = useRef<HTMLButtonElement>(null);
  const panel = useModal<HTMLDivElement>({ onClose: onNo, first: safe });
  const titleId = useId();
  const textId = useId();
  return (
    <div className="dialog">
      <div
        ref={panel}
        className="dialog__panel"
        role="alertdialog"
        aria-modal="true"
        aria-labelledby={titleId}
        aria-describedby={textId}
        tabIndex={-1}
      >
        <h2 className="dialog__title" id={titleId}>
          {title}
        </h2>
        <div id={textId}>{children}</div>
        <div className="dialog__actions">
          <button ref={safe} type="button" className="button" onClick={onNo}>
            {no}
          </button>
          <button
            type="button"
            className={`button button--primary ${danger ? "button--danger" : ""}`}
            disabled={busy}
            onClick={onYes}
          >
            {yes}
          </button>
        </div>
      </div>
    </div>
  );
}
