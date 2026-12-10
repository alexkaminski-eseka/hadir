import { useEffect, useRef, useState, type RefObject } from "react";

// A layer over the page: a drawer or a dialog. While it is open the keyboard belongs to it.
// Focus moves in when it opens, Tab goes round inside it, Escape closes it, and focus goes
// back to the control that opened it. Layers can lie on each other: only the top one listens.

const CAN_TAKE_FOCUS =
  'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), [tabindex]:not([tabindex="-1"])';

const open: symbol[] = [];

type Options = {
  onClose: () => void;
  // What gets the focus when the layer opens. Without it, the first control inside does.
  first?: RefObject<HTMLElement | null>;
};

export function useModal<T extends HTMLElement>({ onClose, first }: Options): RefObject<T | null> {
  const layer = useRef<T>(null);
  // Read while this layer is drawn for the first time, before the page behind it is taken
  // out of reach: after that, the page no longer says what had the focus.
  const [opener] = useState(() => document.activeElement as HTMLElement | null);
  const close = useRef(onClose);
  useEffect(() => {
    close.current = onClose;
  }, [onClose]);

  useEffect(() => {
    const node = layer.current;
    if (!node) return;
    const id = Symbol("layer");
    open.push(id);
    const inside = () =>
      [...node.querySelectorAll<HTMLElement>(CAN_TAKE_FOCUS)].filter(
        (element) => element.getClientRects().length > 0,
      );
    (first?.current ?? inside()[0] ?? node).focus();

    const onKey = (event: KeyboardEvent) => {
      if (open[open.length - 1] !== id) return;
      if (event.key === "Escape") {
        event.preventDefault();
        close.current();
        return;
      }
      if (event.key !== "Tab") return;
      const stops = inside();
      if (stops.length === 0) {
        event.preventDefault();
        return;
      }
      const start = stops[0];
      const end = stops[stops.length - 1];
      const active = document.activeElement;
      if (!node.contains(active)) {
        event.preventDefault();
        start.focus();
      } else if (event.shiftKey && active === start) {
        event.preventDefault();
        end.focus();
      } else if (!event.shiftKey && active === end) {
        event.preventDefault();
        start.focus();
      }
    };
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("keydown", onKey);
      open.splice(open.indexOf(id), 1);
      // Back to the control that opened the layer. If it has gone, to the top of the page's
      // content, so that the next Tab starts from a known place.
      const back = opener?.isConnected ? opener : document.getElementById("content");
      back?.focus();
    };
    // The layer is set up once, when it opens.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return layer;
}
