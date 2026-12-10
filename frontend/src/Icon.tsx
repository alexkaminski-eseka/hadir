import type { ReactNode } from "react";

// The icons the screens use, drawn here so that nothing is loaded from outside. One grid of
// 16 by 16, one stroke width, round ends. An icon never stands alone for a state: a word
// sits next to it, or the control it is in has a name a screen reader can say.

export type IconName =
  | "alert"
  | "arrow-in"
  | "calendar"
  | "chat"
  | "check"
  | "circle"
  | "circle-dashed"
  | "clock"
  | "close"
  | "flag"
  | "info"
  | "link"
  | "link-off"
  | "lock"
  | "pause"
  | "person"
  | "person-check"
  | "phone"
  | "pin"
  | "play"
  | "qr"
  | "refresh"
  | "send"
  | "spinner"
  | "urgent"
  | "video";

const SHAPES: Record<IconName, ReactNode> = {
  alert: (
    <>
      <path d="M8 2.2 14.3 13H1.7z" />
      <path d="M8 6.5v3.1M8 11.4v.1" />
    </>
  ),
  "arrow-in": <path d="M2 8h8.5M7.5 4.8 10.7 8l-3.2 3.2M13.5 3v10" />,
  calendar: (
    <>
      <rect x="2.2" y="3.3" width="11.6" height="10.2" rx="1.5" />
      <path d="M2.2 6.6h11.6M5.4 1.9v2.8M10.6 1.9v2.8" />
    </>
  ),
  chat: <path d="M2.3 3.3h11.4v7.4H7.6l-3.2 2.6v-2.6H2.3z" />,
  check: <path d="M2.8 8.6 6.2 12l7-7.6" />,
  circle: <circle cx="8" cy="8" r="5.6" />,
  "circle-dashed": <circle cx="8" cy="8" r="5.6" strokeDasharray="2.4 2.5" />,
  clock: (
    <>
      <circle cx="8" cy="8" r="5.9" />
      <path d="M8 4.6V8l2.3 1.5" />
    </>
  ),
  close: <path d="m4 4 8 8M12 4l-8 8" />,
  flag: <path d="M3.5 14.2V2.3M3.5 3h8.4l-1.7 2.7 1.7 2.8H3.5" />,
  info: (
    <>
      <circle cx="8" cy="8" r="5.9" />
      <path d="M8 7.3v3.5M8 5.1v.1" />
    </>
  ),
  link: (
    <>
      <path d="M6.9 9.1a2.5 2.5 0 0 0 3.6 0l2.2-2.2a2.5 2.5 0 0 0-3.6-3.6l-.8.8" />
      <path d="M9.1 6.9a2.5 2.5 0 0 0-3.6 0L3.3 9.1a2.5 2.5 0 0 0 3.6 3.6l.8-.8" />
    </>
  ),
  "link-off": (
    <>
      <path d="M10.6 8.9l2.1-2a2.5 2.5 0 0 0-3.6-3.6l-.8.8" />
      <path d="M5.4 7.1l-2.1 2a2.5 2.5 0 0 0 3.6 3.6l.8-.8" />
      <path d="M2.6 2.6l10.8 10.8" />
    </>
  ),
  lock: (
    <>
      <rect x="3.3" y="7" width="9.4" height="6.7" rx="1.3" />
      <path d="M5.4 7V5.1a2.6 2.6 0 0 1 5.2 0V7" />
    </>
  ),
  pause: <path d="M5.5 3.4v9.2M10.5 3.4v9.2" />,
  person: (
    <>
      <circle cx="8" cy="5.2" r="2.6" />
      <path d="M2.9 13.6c.6-2.7 2.6-4.1 5.1-4.1s4.5 1.4 5.1 4.1" />
    </>
  ),
  "person-check": (
    <>
      <circle cx="6.4" cy="5.2" r="2.6" />
      <path d="M1.5 13.6c.6-2.7 2.5-4.1 4.9-4.1 1 0 1.9.2 2.6.7" />
      <path d="m9.9 11.9 1.7 1.7 3-3.4" />
    </>
  ),
  phone: (
    <path d="M4.3 2.4h2l1 2.7-1.4 1a6.4 6.4 0 0 0 4 4l1-1.4 2.7 1v2a1.3 1.3 0 0 1-1.4 1.3A10.4 10.4 0 0 1 3 3.8a1.3 1.3 0 0 1 1.3-1.4z" />
  ),
  pin: (
    <>
      <path d="M8 14.2s4.6-4 4.6-7.6a4.6 4.6 0 0 0-9.2 0c0 3.6 4.6 7.6 4.6 7.6z" />
      <circle cx="8" cy="6.5" r="1.7" />
    </>
  ),
  play: <path d="M5 3.2 12.8 8 5 12.8z" />,
  qr: (
    <>
      <rect x="2.3" y="2.3" width="4.4" height="4.4" rx="0.6" />
      <rect x="9.3" y="2.3" width="4.4" height="4.4" rx="0.6" />
      <rect x="2.3" y="9.3" width="4.4" height="4.4" rx="0.6" />
      <path d="M9.5 9.5h1.6v1.6M13.5 9.5v4h-2.4M9.5 13.5v-.2" />
    </>
  ),
  refresh: (
    <>
      <path d="M13.2 8a5.2 5.2 0 1 1-1.6-3.7" />
      <path d="M13.3 2.6v3h-3" />
    </>
  ),
  send: <path d="M13.9 2.1 2.2 6.7l4.6 2 2 4.6zM6.8 8.7l3-3" />,
  spinner: <path d="M8 2.1a5.9 5.9 0 1 0 5.9 5.9" />,
  urgent: (
    <>
      <path d="M5.5 2.1h5l3.4 3.4v5l-3.4 3.4h-5l-3.4-3.4v-5z" />
      <path d="M8 5v3.6M8 10.8v.1" />
    </>
  ),
  video: (
    <>
      <rect x="1.4" y="4" width="8.8" height="8" rx="1.5" />
      <path d="M10.2 7 14.6 4.6v6.8L10.2 9z" />
    </>
  ),
};

type Props = {
  name: IconName;
  // Extra class names, for a size or a hook a test looks for.
  className?: string;
  // Only for an icon that stands without a word. With a word next to it, leave this out.
  label?: string;
};

export function Icon({ name, className, label }: Props) {
  return (
    <svg
      className={className ? `icon ${className}` : "icon"}
      viewBox="0 0 16 16"
      focusable="false"
      role={label ? "img" : undefined}
      aria-label={label}
      aria-hidden={label ? undefined : true}
    >
      {SHAPES[name]}
    </svg>
  );
}
