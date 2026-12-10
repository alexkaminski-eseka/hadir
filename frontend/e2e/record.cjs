// Records the demo as one silent video, against a running app: the coordinator's console and
// a patient's phone side by side, with a line under them that says what is happening. It
// checks nothing: walkthrough.cjs does that. What a model answers is different every time,
// so watch a recording before you show it.
//
//   make frontend && make api                 (in one terminal; DEMO_JOIN_CODE must be set)
//   npm install --no-save playwright          (once, in frontend/)
//   COORDINATOR_KEY=... DEMO_JOIN_CODE=... OUT=<a folder> node e2e/record.cjs
//
// Writes demo.webm and a picture of each screen as it ended into OUT.
// Optional: BASE_URL (default http://localhost:8000), CHROME_PATH (use an installed Chrome).
// Run it on a freshly started or freshly reset app. With the LLM agent every turn is a paid
// model call. The join code is on the screen in the film, so use one made for the film.
//
// How the film is made: each of the two screens sends its pictures to a third page, the
// stage, and the stage is what is recorded. The app's own pages are shown as they are. Two
// things are added for the viewer: a ring where the pointer is, and the lines on the stage.

const { chromium } = require("playwright");

const BASE = process.env.BASE_URL ?? "http://localhost:8000";
const KEY = process.env.COORDINATOR_KEY;
const JOIN_CODE = process.env.DEMO_JOIN_CODE;
const OUT = process.env.OUT;

const STAGE = { width: 1920, height: 1080 };
const DESK = { width: 1440, height: 900 };
const PHONE = { width: 390, height: 844 };
// What the patient writes. The answers are the agent's, so the story allows for more than one.
const LINE = "I can only come late in the day.";
// The words on the button a patient taps to ask for another time.
const ANOTHER = "I need another time";
// The two late consults of the clinic day. A new patient who books one gets the clinic's
// warning. The search lists a time with a warning only when the patient names it, so the
// patient in the film asks for one that is still free on the coordinator's sheet.
const LATE_STARTS = ["15:20", "15:40"];
const LATE = / at 15:[24]0$/;

const pause = (page, seconds) => page.waitForTimeout(seconds * 1000);
// The story goes on whatever happened, so that a slow answer still leaves a recording.
const attempt = (step) =>
  step.then(
    () => true,
    () => false,
  );

const STAGE_PAGE = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Hadir: a recording of the demo</title>
<style>
  * { box-sizing: border-box; margin: 0; }
  body { width: 1920px; height: 1080px; overflow: hidden; background: #10161d; color: #f2f5f8;
    font-family: system-ui, "Segoe UI", sans-serif; }
  .label { position: absolute; top: 0; height: 56px; display: flex; align-items: center;
    font-size: 20px; font-weight: 600; letter-spacing: 0.02em; color: #b9c4cf; }
  .label--desk { left: 24px; }
  .label--phone { left: 1497px; }
  .label--note { right: 33px; font-weight: 400; font-size: 16px; color: #8795a3; }
  .screen { position: absolute; background: #1a222b; overflow: hidden; }
  .screen img { display: none; width: 100%; height: 100%; }
  .screen--desk { left: 24px; top: 56px; width: 1440px; height: 900px; border-radius: 6px; }
  .screen--phone { left: 1497px; top: 84px; width: 390px; height: 844px; border-radius: 18px;
    outline: 3px solid #2c3742; }
  .screen__wait { position: absolute; inset: 0; display: flex; align-items: center;
    justify-content: center; padding: 40px; text-align: center; font-size: 19px;
    line-height: 1.5; color: #8795a3; }
  .caption { position: absolute; left: 24px; right: 33px; top: 956px; height: 124px;
    display: flex; align-items: center; justify-content: center; text-align: center;
    font-size: 29px; line-height: 1.35; font-weight: 500; text-wrap: balance; }
</style>
</head>
<body>
  <div class="label label--desk">The coordinator's console</div>
  <div class="label label--phone">A patient's phone</div>
  <div class="screen screen--desk"><img id="desk" alt=""></div>
  <div class="screen screen--phone">
    <p class="screen__wait" id="phone-wait">A patient joins after the outreach run.</p>
    <img id="phone" alt="">
  </div>
  <p class="caption" id="caption"></p>
</body>
</html>`;

// A ring where the pointer is, so that a viewer sees what is pressed. It is drawn in the
// page and takes no clicks.
function pointerRing() {
  const ring = document.createElement("div");
  Object.assign(ring.style, {
    position: "fixed",
    zIndex: "2147483647",
    left: "-100px",
    top: "-100px",
    width: "26px",
    height: "26px",
    margin: "-13px 0 0 -13px",
    borderRadius: "50%",
    background: "rgba(255, 176, 0, 0.35)",
    border: "2px solid rgba(190, 110, 0, 0.9)",
    pointerEvents: "none",
    opacity: "0",
    transition: "left 300ms ease-out, top 300ms ease-out, transform 120ms ease-out, opacity 400ms",
  });
  let rest;
  const place = () => {
    if (document.body && !ring.isConnected) document.body.appendChild(ring);
    // It fades once the pointer has been still for two seconds.
    ring.style.opacity = "1";
    clearTimeout(rest);
    rest = setTimeout(() => (ring.style.opacity = "0"), 2000);
  };
  document.addEventListener("DOMContentLoaded", place);
  addEventListener(
    "mousemove",
    (event) => {
      place();
      ring.style.left = `${event.clientX}px`;
      ring.style.top = `${event.clientY}px`;
    },
    true,
  );
  addEventListener(
    "mousedown",
    () => {
      place();
      ring.style.transform = "scale(0.55)";
    },
    true,
  );
  addEventListener("mouseup", () => (ring.style.transform = "scale(1)"), true);
}

// Sends what a page shows to one picture on the stage. A picture arrives when the page
// changes. If they come faster than the stage takes them, only the newest is kept.
async function mirror(page, stage, slot, size) {
  const session = await page.context().newCDPSession(page);
  let newest = null;
  let busy = false;
  session.on("Page.screencastFrame", async ({ data, sessionId }) => {
    session.send("Page.screencastFrameAck", { sessionId }).catch(() => undefined);
    newest = data;
    if (busy) return;
    busy = true;
    while (newest) {
      const picture = newest;
      newest = null;
      await stage
        .evaluate(
          ([id, jpeg]) => {
            const image = document.getElementById(id);
            image.src = `data:image/jpeg;base64,${jpeg}`;
            image.style.display = "block";
            document.getElementById(`${id}-wait`)?.remove();
          },
          [slot, picture],
        )
        .catch(() => undefined);
    }
    busy = false;
  });
  await session.send("Page.startScreencast", {
    format: "jpeg",
    quality: 85,
    maxWidth: size.width,
    maxHeight: size.height,
  });
}

// Moves the pointer to a button, waits so that a viewer can follow, then presses it.
async function press(page, target, wait = 0.7) {
  const button = typeof target === "string" ? page.locator(target).first() : target;
  await button.scrollIntoViewIfNeeded();
  await button.hover();
  await pause(page, wait);
  await button.click();
}

const scrollSheet = (page, top) =>
  page.evaluate((to) => document.querySelector(".sheet__scroll")?.scrollTo({ top: to, behavior: "smooth" }), top);

// The patient's turn is over when the typing mark has gone and something new is there: an
// answer, the clinic's warning card or the end of the conversation. The typing mark is an
// agent bubble too, so it is not counted.
const answered = (chat, before) =>
  attempt(
    chat.waitForFunction(
      (count) =>
        document.querySelector(".bubble--typing") === null &&
        (document.querySelectorAll(".bubble--agent").length > count ||
          document.querySelector(".card--warning") !== null ||
          document.querySelector(".chat__closed") !== null),
      before,
      { timeout: 60000 },
    ),
  );

async function main() {
  if (!KEY || !JOIN_CODE || !OUT) throw new Error("Set COORDINATOR_KEY, DEMO_JOIN_CODE and OUT.");
  const browser = await chromium.launch({
    executablePath: process.env.CHROME_PATH || undefined,
    args: ["--no-sandbox"],
  });

  // --- the stage: the only page that is recorded ---
  const theatre = await browser.newContext({ viewport: STAGE, recordVideo: { dir: OUT, size: STAGE } });
  const stage = await theatre.newPage();
  await stage.setContent(STAGE_PAGE);
  const say = (words) =>
    stage.evaluate((text) => (document.getElementById("caption").textContent = text), words);

  // --- the coordinator starts the day ---
  const desk = await browser.newContext({ viewport: DESK });
  await desk.addInitScript(pointerRing);
  const page = await desk.newPage();
  await mirror(page, stage, "desk", DESK);
  await page.goto(`${BASE}/`);
  await page.waitForSelector(".login__form");
  await say("Hadir turns no-show predictions into attended appointments. This is the running app, with synthetic data.");
  await pause(page, 5);
  await say("The coordinator logs in to the clinic's console.");
  await page.fill("input[type=password]", KEY);
  await press(page, 'button:has-text("Log in")');
  await page.waitForSelector(".sheet");
  await pause(page, 2);
  await say("Tomorrow's clinic day. A risk model has scored every visit, and the agent will contact the patients most likely to miss theirs.");
  await pause(page, 8);

  const scripted = /Patients:\s*scripted/i.test(await page.innerText("body"));
  const played = scripted ? "the patients follow a script" : "a model plays the patients";
  await say(`The coordinator starts the outreach. The agent chats with each of those patients. In this recording ${played}.`);
  await press(page, 'button:has-text("Start tomorrow\'s outreach")');
  const finished = attempt(page.waitForSelector("text=Outreach finished", { timeout: 420000 }));
  // What is said and shown while the run goes on. A beat is left out if the run ends first.
  const beats = [
    [18, () => say("A card on the sheet changes when its conversation ends: the visit is confirmed, moved, changed to a video visit, or passed to a person.")],
    [20, () => say("The agent can only use tools that are tied to one conversation. The booking rules are in code, and code refuses what the clinic does not allow.")],
    [16, () => scrollSheet(page, 100000)],
    [6, () => say("When a patient gives a time up, it is offered to a patient on the waitlist.")],
    [16, () => scrollSheet(page, 0)],
    [6, () => say("A question about symptoms, a sign of distress or a message from someone other than the patient is passed to a coordinator.")],
    [30, () => say("The totals count this simulated run. Every patient here is made up.")],
  ];
  for (const [seconds, beat] of beats) {
    const first = await Promise.race([finished, pause(page, seconds).then(() => "not yet")]);
    if (first !== "not yet") break;
    await beat();
  }
  await finished;
  await scrollSheet(page, 0);
  await say("Outreach finished. The totals are labelled as a simulated run.");
  await pause(page, 7);

  // --- one conversation in full, then the join code ---
  const resolved = page.locator("button.slot.slot--good").first();
  if (await resolved.count()) {
    await say("Any visit opens in full: what was said, and each step the system recorded.");
    await press(page, resolved);
    await attempt(page.waitForSelector(".drawer__body", { timeout: 5000 }));
    await pause(page, 5);
    await page.evaluate(() =>
      document.querySelector(".drawer__scroll")?.scrollTo({ top: 100000, behavior: "smooth" }),
    );
    await pause(page, 5);
    await page.keyboard.press("Escape");
    await pause(page, 1);
  }
  await say("With the join code, someone in the room can play a patient.");
  await press(page, 'button:has-text("Join code")');
  await attempt(page.waitForSelector(".qr", { timeout: 5000 }));
  await pause(page, 5);
  await page.keyboard.press("Escape");

  // --- a patient joins on a phone ---
  const phone = await browser.newContext({ viewport: PHONE, deviceScaleFactor: 2 });
  await phone.addInitScript(pointerRing);
  // The first reserved appointment is a breathing test. Claim it, so that the phone gets the
  // second one: a new patient's consultation, where the late-slot warning applies.
  await phone.request.post(`${BASE}/api/demo/join`, { data: { code: JOIN_CODE, first_name: "First" } });
  const chat = await phone.newPage();
  await mirror(chat, stage, "phone", PHONE);
  await chat.goto(`${BASE}/join?code=${encodeURIComponent(JOIN_CODE)}`);
  await say("A patient joins on a phone. The demo gives them a made-up date of birth.");
  await chat.locator("input").pressSequentially("Sam", { delay: 120 });
  await press(chat, 'button:has-text("Join")');
  await chat.waitForSelector(".join__date");
  const born = new Date(`${await chat.innerText(".join__date")} 12:00`);
  await pause(chat, 4);
  await press(chat, "text=Open my chat");
  await chat.waitForSelector(".born");
  await say("The identity check is a form. The model never sees a date of birth.");
  await pause(chat, 2);
  await chat.selectOption('select[aria-label="Day"]', String(born.getDate()));
  await pause(chat, 0.5);
  await chat.selectOption('select[aria-label="Month"]', String(born.getMonth() + 1));
  await pause(chat, 0.5);
  await chat.selectOption('select[aria-label="Year"]', String(born.getFullYear()));
  await pause(chat, 1);
  await press(chat, 'button:has-text("Confirm")');
  await attempt(chat.waitForSelector(".visit", { timeout: 60000 }));
  await attempt(chat.waitForSelector(".reply", { timeout: 60000 }));
  await say("Now the patient sees their own visit. They can tap an answer or write their own.");
  await pause(chat, 7);

  // A turn is one message from the patient, tapped or written, and what comes back.
  const settled = async () =>
    (await chat.locator(".card--warning").count()) + (await chat.locator(".chat__closed").count()) > 0;
  const tap = async (words, caption) => {
    const before = await chat.locator(".bubble--agent").count();
    const button = chat.locator(".reply", { hasText: words }).last();
    await button.scrollIntoViewIfNeeded();
    await button.hover();
    await pause(chat, 0.8);
    await button.click();
    if (caption) await say(caption);
    const shown = Date.now();
    await answered(chat, before);
    // A fast answer must not take the line away before it can be read.
    if (caption) await pause(chat, Math.max(0, 5 - (Date.now() - shown) / 1000));
    // The agent may ask a question in place of acting. The tapped answer can be tapped again.
    const again = chat.locator('.reply[aria-pressed="true"]:enabled');
    if (!(await settled()) && (await again.count())) {
      const second = await chat.locator(".bubble--agent").count();
      await pause(chat, 5);
      await again.click();
      await answered(chat, second);
    }
  };
  const write = async (words) => {
    if ((await chat.locator(".composer__input").count()) === 0) return;
    const before = await chat.locator(".bubble--agent").count();
    await chat.locator(".composer__input").pressSequentially(words, { delay: 45 });
    await pause(chat, 0.6);
    await press(chat, 'button:has-text("Send")', 0.4);
    await answered(chat, before);
  };
  const times = async () => {
    const words = (await chat.locator(".reply").allInnerTexts()).map((text) => text.trim());
    return words.filter((text) => / at \d\d:\d\d$/.test(text));
  };

  // First a tap: the patient asks for another time, and the agent lists what it found.
  const ONE_TAP = "One tap is one answer: the tapped button is marked and the others are switched off.";
  if (await chat.locator(".reply", { hasText: ANOTHER }).count()) await tap(ANOTHER, ONE_TAP);
  else await write(`${ANOTHER}.`);
  if ((await times()).length) {
    await say("The times the agent found are buttons. They come from the booking system's record, not from the model's words.");
    await pause(chat, 8);
  }

  // Then the patient's own words. They ask for a late time that the sheet shows as free.
  if (!(await settled())) {
    const free = await page.evaluate(
      (late) =>
        [...document.querySelectorAll(".slot")]
          .filter(
            (slot) =>
              slot.querySelector(".slot__who")?.textContent.trim() === "New patient" &&
              slot.querySelector(".slot__label")?.textContent.trim() === "Open",
          )
          .map((slot) => slot.querySelector(".slot__time")?.textContent.trim())
          .filter((time) => late.includes(time)),
      LATE_STARTS,
    );
    await say("The patient can also write. This one can only come late in the day.");
    await write(free.length ? `${LINE} Is ${free[free.length - 1]} tomorrow free?` : LINE);
  }

  // The agent either shows the clinic's warning at once or lists the late time as one more
  // button. Then the patient taps it: the late one if it is listed, the last one if not.
  if (!(await settled())) {
    const offered = await times();
    if (offered.length) {
      await pause(chat, 5);
      await tap(offered.findLast((text) => LATE.test(text)) ?? offered[offered.length - 1], ONE_TAP);
    }
  }
  if (await chat.locator(".card--warning").count()) {
    await say("This time is late for a new patient. Code shows the clinic's warning, and its text is a placeholder here. The patient can still book.");
    await pause(chat, 9);
    await press(chat, 'button:has-text("Book it anyway")');
    await attempt(chat.waitForSelector(".chat__closed", { timeout: 60000 }));
  }
  if (await chat.locator(".chat__closed").count()) {
    await say("Booked. Code records the patient's choice and closes the conversation.");
  }
  await pause(chat, 7);
  await attempt(chat.screenshot({ path: `${OUT}/phone-at-the-end.png`, fullPage: true }));

  // --- back at the desk: the sheet shows what the patient did ---
  const card = page.locator(".slot", { has: page.locator(".slot__who", { hasText: /^Sam / }) }).first();
  if (await card.count()) {
    const booked = (await chat.locator(".chat__closed").count()) > 0;
    await say(`The coordinator's sheet shows the patient's visit${booked ? " at its new time" : ""}.`);
    await card.evaluate((slot) => slot.scrollIntoView({ behavior: "smooth", block: "center" }));
    await pause(page, 2);
    await card.hover();
    await pause(page, 5);
    await say("And the conversation behind it: what was said, and each step the system recorded.");
    await card.click();
    await attempt(page.waitForSelector(".drawer__body", { timeout: 5000 }));
    await pause(page, 5);
    await page.evaluate(() =>
      document.querySelector(".drawer__scroll")?.scrollTo({ top: 100000, behavior: "smooth" }),
    );
    await pause(page, 6);
    await page.keyboard.press("Escape");
    await pause(page, 1);
  }
  await attempt(page.screenshot({ path: `${OUT}/console-at-the-end.png`, fullPage: true }));
  await say("Hadir: a silent recording of the running app. Simulated clinic day, synthetic data.");
  await pause(stage, 4);
  await attempt(stage.screenshot({ path: `${OUT}/demo-at-the-end.png` }));

  const film = stage.video();
  await phone.close();
  await desk.close();
  await theatre.close();
  await film.saveAs(`${OUT}/demo.webm`);
  await film.delete();
  await browser.close();
  console.log(`Recorded demo.webm in ${OUT}.`);
}

main().catch((error) => {
  console.error(`\n${error.message}`);
  process.exit(1);
});
