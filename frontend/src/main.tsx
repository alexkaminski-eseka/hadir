// The fonts are files of the app itself: nothing is loaded from another host. Only the Latin
// files and the weights the stylesheet uses. The Arabic face is for the wordmark and for a
// message typed in Arabic.
import "@fontsource/figtree/latin-600.css";
import "@fontsource/figtree/latin-700.css";
import "@fontsource/noto-sans/latin-400.css";
import "@fontsource/noto-sans/latin-500.css";
import "@fontsource/noto-sans/latin-600.css";
import "@fontsource/ibm-plex-sans-arabic/arabic-400.css";
import "@fontsource/ibm-plex-sans-arabic/arabic-600.css";
import "./styles.css";

import { StrictMode } from "react";
import { createRoot } from "react-dom/client";

import { Console } from "./console/Console";
import { Chat } from "./patient/Chat";
import { Join } from "./patient/Join";

// Three pages, so no router: the coordinator console, a patient's chat, and the join page.
function Page() {
  const path = window.location.pathname;
  if (path.startsWith("/chat")) return <Chat />;
  if (path.startsWith("/join")) return <Join />;
  return <Console />;
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <Page />
  </StrictMode>,
);
