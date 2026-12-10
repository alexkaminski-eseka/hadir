import qrcode from "qrcode-generator";
import { useEffect, useMemo, useRef, useState } from "react";

import { coordinator } from "../api";
import { Icon } from "../Icon";
import { useModal } from "./useModal";

const QUIET = 4; // the blank margin a scanner needs, in modules

// A QR code drawn in the page from the text itself. Nothing is sent anywhere to make it.
export function QrCode({ text, label }: { text: string; label: string }) {
  const { size, dark } = useMemo(() => {
    const code = qrcode(0, "M");
    code.addData(text);
    code.make();
    const count = code.getModuleCount();
    const squares: string[] = [];
    for (let row = 0; row < count; row += 1)
      for (let column = 0; column < count; column += 1)
        if (code.isDark(row, column)) squares.push(`M${column} ${row}h1v1h-1z`);
    return { size: count, dark: squares.join("") };
  }, [text]);
  const side = size + 2 * QUIET;
  return (
    <svg
      className="qr"
      viewBox={`${-QUIET} ${-QUIET} ${side} ${side}`}
      shapeRendering="crispEdges"
      role="img"
      aria-label={label}
    >
      <rect x={-QUIET} y={-QUIET} width={side} height={side} fill="#fff" />
      <path d={dark} fill="#000" />
    </svg>
  );
}

type Props = { used: number; max: number; onClose: () => void };

// How someone in the room becomes one of tomorrow's patients: a code to scan, and the same
// link in words.
export function JoinPanel({ used, max, onClose }: Props) {
  const [link, setLink] = useState<string | null>(null);
  const [path, setPath] = useState<string | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const closeButton = useRef<HTMLButtonElement>(null);
  const panel = useModal<HTMLDivElement>({ onClose, first: closeButton });

  useEffect(() => {
    let current = true;
    coordinator
      .joinLink()
      .then((answer) => {
        if (!current) return;
        if (answer.path) {
          setPath(answer.path);
          setLink(`${answer.base_url ?? window.location.origin}${answer.path}`);
        } else setProblem("Live join is switched off: no join code is set.");
      })
      .catch(() => current && setProblem("The join link could not be loaded."));
    return () => {
      current = false;
    };
  }, []);

  // The patient's side in a window the size of a phone, for showing both sides on one screen.
  // It opens at this page's own address, so it works wherever the console does, localhost
  // included. Where the screen has room to the right of this window, it goes there, and a
  // click on the console cannot cover it. Otherwise it lies over this window's right edge.
  const openHere = () => {
    if (!path) return;
    const width = 400;
    const height = Math.min(820, window.screen.availHeight - 80);
    const frame = 16; // what a browser adds around the page, left and right together
    // Chrome, Edge and Firefox say where this window's screen starts. A browser that does
    // not is taken to have one screen.
    const screenStart = (window.screen as Screen & { availLeft?: number }).availLeft ?? 0;
    const screenEnd = screenStart + window.screen.availWidth;
    const windowEnd = window.screenX + window.outerWidth;
    const fromLeft =
      windowEnd + width + frame <= screenEnd
        ? windowEnd
        : Math.max(Math.min(windowEnd, screenEnd) - width - frame - 8, screenStart);
    const fromTop = window.screenY + 72;
    window.open(
      `${window.location.origin}${path}`,
      "_blank",
      `popup=yes,width=${width},height=${height},left=${fromLeft},top=${fromTop}`,
    );
    onClose();
  };

  const left = Math.max(max - used, 0);
  const onlyHere = link !== null && /^https?:\/\/(localhost|127\.0\.0\.1)[:/]/.test(link);
  const loading = link === null && problem === null;
  return (
    <div className="drawer">
      <div className="drawer__scrim" onClick={onClose} />
      <div
        ref={panel}
        className="drawer__panel join-panel"
        role="dialog"
        aria-modal="true"
        aria-labelledby="join-panel-title"
        tabIndex={-1}
      >
        <header className="drawer__head">
          <div>
            <h2 className="drawer__title" id="join-panel-title">
              Join as a patient
            </h2>
            <p className="drawer__meta">
              {left} of {max} places left
            </p>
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
        <div className="join-panel__body">
          <p>
            Scan the code with a phone to become one of tomorrow's patients and talk to the
            assistant. Everything is synthetic: you are given a made-up date of birth.
          </p>
          {loading && (
            <p className="empty" role="status">
              <Icon name="spinner" className="icon--spin" />
              Loading the join link.
            </p>
          )}
          {link && <QrCode text={link} label="QR code for the join link" />}
          {link && <p className="join-panel__link">{link}</p>}
          {onlyHere && (
            <p className="join-panel__note">
              This link works on this computer only. A phone needs the app at an address it can
              reach.
            </p>
          )}
          {path && (
            <button
              type="button"
              className="button button--primary join-panel__open"
              onClick={openHere}
            >
              <Icon name="phone" />
              Open a phone-sized window here
            </button>
          )}
          {path && (
            <p className="join-panel__note">
              No phone to hand, or one shared screen? This opens the patient's side in a small
              window beside the console.
            </p>
          )}
          {problem && (
            <p className="problem" role="alert">
              <Icon name="urgent" />
              <span className="problem__text">{problem}</span>
            </p>
          )}
        </div>
      </div>
    </div>
  );
}
