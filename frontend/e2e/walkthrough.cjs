// A walk through the screens in a real browser, against a running app. It is how the screens
// were checked. It is not part of `make test`: it needs Playwright and a browser.
//
//   make frontend && make api                 (in one terminal; DEMO_JOIN_CODE must be set)
//   npm install --no-save playwright          (once, in frontend/)
//   COORDINATOR_KEY=... DEMO_JOIN_CODE=... node e2e/walkthrough.cjs
//
// Optional: BASE_URL (default http://localhost:8000), CHROME_PATH (use an installed Chrome),
// SHOTS (a folder for screenshots). Run it on a freshly started or freshly reset app.

const { chromium } = require("playwright");

const BASE = process.env.BASE_URL ?? "http://localhost:8000";
const KEY = process.env.COORDINATOR_KEY;
const JOIN_CODE = process.env.DEMO_JOIN_CODE;
const SHOTS = process.env.SHOTS;

function check(condition, what) {
  if (!condition) throw new Error(`Check failed: ${what}`);
  console.log(`ok   ${what}`);
}

async function main() {
  if (!KEY || !JOIN_CODE) throw new Error("Set COORDINATOR_KEY and DEMO_JOIN_CODE.");
  const browser = await chromium.launch({
    executablePath: process.env.CHROME_PATH || undefined,
    args: ["--no-sandbox"],
  });
  const problems = [];
  const watch = (page, name) => {
    page.on("pageerror", (error) => problems.push(`${name}: ${error.message}`));
    page.on("console", (message) => {
      // The first status check before logging in is refused on purpose. Anything else is a fault,
      // including a script or font blocked by the content security policy.
      const expected = message.text().includes("401");
      if (message.type() === "error" && !expected) problems.push(`${name}: ${message.text()}`);
    });
  };
  const shot = async (page, name, options = {}) => {
    if (SHOTS) await page.screenshot({ path: `${SHOTS}/${name}.png`, ...options });
  };

  // --- the coordinator, on a desktop screen ---
  const desk = await browser.newContext({ viewport: { width: 1600, height: 1000 } });
  const page = await desk.newPage();
  watch(page, "console");
  await page.goto(`${BASE}/`);
  await page.waitForSelector(".login__form");
  await shot(page, "1-login");
  await page.fill("input[type=password]", KEY);
  await page.click('button:has-text("Log in")');
  await page.waitForSelector(".sheet");
  check((await page.locator(".slot").count()) > 30, "the day sheet shows the clinic day");
  await shot(page, "2-before-the-run", { fullPage: true });

  // A run ends without an event of its own, so the console's last look can come too early.
  // Make that happen here: the first answer that says the run has finished is changed to say
  // it is still in progress. No event follows it, so the console has to ask again by itself.
  let heldBack = false;
  const tooEarly = async (route) => {
    const answer = await route.fetch();
    const status = await answer.json();
    if (status.run?.state !== "FINISHED" || heldBack) return route.fulfill({ response: answer });
    heldBack = true;
    await route.fulfill({ response: answer, json: { ...status, run: { ...status.run, state: "RUNNING" } } });
  };
  await page.route("**/api/coordinator/status", tooEarly);

  await page.click('button:has-text("Start tomorrow\'s outreach")');
  await page.waitForSelector(".slot--stamped", { timeout: 20000 });
  check(true, "slots are stamped as live events arrive");
  await page.waitForSelector("text=Outreach finished", { timeout: 180000 });
  check(heldBack, "the console learns that the run has ended, even when its last look came too early");
  await page.unroute("**/api/coordinator/status", tooEarly);
  await page.waitForTimeout(1000);
  await shot(page, "3-after-the-run", { fullPage: true });
  check((await page.locator(".slot--good").count()) > 0, "some appointments were resolved");
  check((await page.locator(".slip").count()) > 0, "some conversations were handed to a person");
  // A conversation stopped for distress stays with a person. Its card has "Resolve" and no
  // button that hands the chat back to the agent. The app refuses that hand-back too.
  check(
    (await page.locator(".slip--urgent").count()) === 1 &&
      (await page.locator(".slip--urgent .slip__actions button", { hasText: "Resolve" }).count()) === 1,
    "the urgent card for distress can be resolved, and has no button to hand the chat back",
  );
  check((await page.locator(".activity__item").count()) > 0, "the activity list filled up");
  check((await page.innerText(".ledger")).includes("Simulated run"), "the totals are labelled");
  check(
    (await page.innerText(".ledger")).includes("simulated attendance"),
    "the value protected is shown, and labelled as simulated",
  );
  check(
    (await page.locator(".slot--video .video-mark").count()) > 0,
    "a visit moved to video is marked on the sheet",
  );

  await page.locator("button.slot.slot--good").first().click();
  await page.waitForSelector(".drawer__body");
  await page.waitForTimeout(400);
  check((await page.locator(".turn").count()) > 1, "a conversation opens with its messages");
  await shot(page, "4-conversation");
  await page.keyboard.press("Escape");

  // --- the join code, as the room sees it ---
  await page.click('button:has-text("Join code")');
  await page.waitForSelector(".qr");
  const joinLink = (await page.innerText(".join-panel__link")).trim();
  check(
    joinLink === `${BASE}/join?code=${encodeURIComponent(JOIN_CODE)}`,
    "the join panel shows the join link under its QR code",
  );
  await page.waitForTimeout(300);
  await shot(page, "5-join-code");
  await page.locator(".qr").screenshot({ path: SHOTS ? `${SHOTS}/5-qr.png` : undefined });

  // --- the patient's side beside the console, for a demo on one screen with no phone ---
  const [beside] = await Promise.all([
    page.waitForEvent("popup"),
    page.click('button:has-text("Open a phone-sized window here")'),
  ]);
  watch(beside, "patient beside the console");
  await beside.waitForSelector(".join__form");
  check(
    beside.url() === `${new URL(BASE).origin}/join?code=${encodeURIComponent(JOIN_CODE)}`,
    "the join panel opens the patient's side in a window of its own, at the console's address",
  );
  check((await page.locator(".join-panel").count()) === 0, "the join panel closes, so the console is in view");
  // This participant takes the first reserved appointment, a breathing test. So the phone
  // below gets the second one: a new patient's consultation, where the late-slot warning applies.
  await beside.fill("input", "First");
  await beside.click('button:has-text("Join")');
  await beside.waitForSelector(".join__date");
  const bornBeside = new Date(`${await beside.innerText(".join__date")} 12:00`);
  await beside.click("text=Open my chat");
  await beside.waitForSelector(".born");
  await beside.selectOption('select[aria-label="Day"]', String(bornBeside.getDate()));
  await beside.selectOption('select[aria-label="Month"]', String(bornBeside.getMonth() + 1));
  await beside.selectOption('select[aria-label="Year"]', String(bornBeside.getFullYear()));
  await beside.click('button:has-text("Confirm")');
  await beside.waitForSelector(".visit");
  check(true, "a patient in the console's own browser passes the identity form and sees the visit");
  await page.locator(".slot__who", { hasText: /^First / }).waitFor();
  check(true, "the console stays logged in beside it, and its sheet shows the participant");
  await shot(beside, "5-beside-the-console");

  // --- a live participant, on a phone ---
  const phone = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2 });
  const chat = await phone.newPage();
  watch(chat, "patient");
  await chat.goto(joinLink);
  await chat.fill("input", "Sam");
  await chat.click('button:has-text("Join")');
  await chat.waitForSelector(".join__date");
  const born = new Date(`${await chat.innerText(".join__date")} 12:00`);
  await shot(chat, "5-joined");
  check((await chat.locator(".visit").count()) === 0, "no visit is shown before the identity check");
  await chat.click("text=Open my chat");
  check(chat.url().includes("/chat#"), "the chat link carries the token in the fragment");

  await chat.waitForSelector(".born");
  await shot(chat, "6-identity-form");
  await chat.selectOption('select[aria-label="Day"]', String(born.getDate()));
  await chat.selectOption('select[aria-label="Month"]', String(born.getMonth() + 1));
  await chat.selectOption('select[aria-label="Year"]', String(born.getFullYear()));
  await chat.click('button:has-text("Confirm")');
  // The typing mark is an agent bubble too, so it is not counted.
  await chat.waitForFunction(
    () => document.querySelectorAll(".bubble--agent:not(.bubble--typing)").length >= 2,
  );
  check(true, "the identity form passes with the date of birth shown at joining");
  await chat.waitForSelector(".visit");
  check(
    (await chat.innerText(".visit")).includes("In person"),
    "once verified, the patient's screen shows their own visit",
  );

  // Hold the first message back for two seconds, as a slow model would. The patient's own
  // words have to be on the screen within one second, so before any answer can have come.
  // The hold is used once and stays in place: taking it away while a request is still held
  // lets the browser send that request on, and the held one then fails.
  let held = false;
  const slow = async (route) => {
    if (route.request().method() === "POST" && !held) {
      held = true;
      await new Promise((done) => setTimeout(done, 2000));
    }
    await route.continue();
  };
  await chat.route("**/api/patient/messages", slow);
  const shown = (text) =>
    [...document.querySelectorAll(".bubble--patient")].some((b) => b.innerText.includes(text));
  check(
    (await chat.locator(".reply").allInnerTexts()).join("|") ===
      "Confirm my visit|I need another time",
    "a verified patient is offered buttons to confirm or to ask for another time",
  );
  // The first message is typed: the box for free text stays beside the buttons.
  const line = "I can only come late in the day.";
  await chat.fill(".composer__input", line);
  await chat.click('button:has-text("Send")');
  await chat.waitForFunction(shown, line, { timeout: 1000 });
  check(true, "a patient's message is on the screen before the answer arrives");
  // Then the turn ends: the typing mark goes, and the message is still there.
  await chat.waitForFunction(() => document.querySelector(".bubble--typing") === null);
  await chat.waitForFunction(shown, line);

  // The times the assistant listed are buttons under its message. The late one comes last.
  await chat.waitForSelector(".reply");
  const late = chat.locator(".reply").last();
  const lateWords = (await late.innerText()).trim();
  // Which late consult is still free depends on the run: a scripted patient takes one of the two.
  check(/ at 15:[24]0$/.test(lateWords), "the listed times are buttons, with the late one last");
  await shot(chat, "6b-time-buttons", { fullPage: true });

  // One tap is one answer: the rest of that set of buttons is switched off. The first tap
  // here gets a slow answer that brings the same buttons back, as when the assistant asks
  // a question in place of booking. That answer is made up in the browser, and the app
  // never sees this tap.
  await chat.route(
    "**/api/patient/messages",
    async (route) => {
      const headers = await route.request().allHeaders();
      await new Promise((done) => setTimeout(done, 700));
      const same = await chat.request.get(`${BASE}/api/patient/messages?after=1000000`, {
        headers: { authorization: headers["authorization"] },
      });
      await route.fulfill({ response: same });
    },
    { times: 1 },
  );
  await late.click();
  await chat.waitForSelector('.reply[aria-pressed="true"]');
  check(
    (await chat.locator(".reply:enabled").count()) === 0 &&
      (await chat.locator('.reply[aria-pressed="true"]').innerText()).trim() === lateWords,
    "while a tapped answer is on its way, it is marked and no button can be tapped",
  );
  await chat.waitForSelector(".reply:enabled");
  const stillOn = (await chat.locator(".reply:enabled").allInnerTexts()).map((words) => words.trim());
  check(
    stillOn.join("|") === lateWords && (await chat.locator(".reply:disabled").count()) > 0,
    "after a tap, the other buttons of that set stay switched off",
  );
  await shot(chat, "6c-one-tap-one-answer", { fullPage: true });

  // The second tap is the real one.
  await late.click();
  await chat.waitForFunction(shown, lateWords);
  await chat.waitForSelector(".card--warning");
  check((await chat.locator(".reply").count()) === 0, "a tapped time is sent as the patient's message");
  check(true, "asking for a late slot as a new patient shows the clinic's warning");
  await shot(chat, "7-warning-card", { fullPage: true });
  await chat.click('button:has-text("Book it anyway")');
  await chat.waitForSelector(".chat__closed");
  check(true, "the patient can still book it, and the conversation ends");

  // A consult is 20 minutes, so its card is one line high. The flag for a test still to
  // arrange stands on it, and the words are in the card's title.
  const lateCard = page.locator(".slot", { has: page.locator(".slot__who", { hasText: /^Sam / }) });
  await lateCard.locator(".badge--attention").waitFor();
  check(
    (await lateCard.getAttribute("title")).includes("late new patient"),
    "the coordinator's sheet shows the late booking",
  );
  await shot(page, "8-after-the-live-booking", { fullPage: true });

  // --- a third participant, whose follow-up can be a video visit ---
  const video = await phone.newPage();
  watch(video, "video patient");
  await video.goto(joinLink);
  await video.fill("input", "Lee");
  await video.click('button:has-text("Join")');
  await video.waitForSelector(".join__date");
  const bornToo = new Date(`${await video.innerText(".join__date")} 12:00`);
  await video.click("text=Open my chat");
  await video.waitForSelector(".born");
  check((await video.locator(".visit").count()) === 0, "no visit is shown before the identity check");
  await video.selectOption('select[aria-label="Day"]', String(bornToo.getDate()));
  await video.selectOption('select[aria-label="Month"]', String(bornToo.getMonth() + 1));
  await video.selectOption('select[aria-label="Year"]', String(bornToo.getFullYear()));
  await video.click('button:has-text("Confirm")');
  await video.waitForSelector(".visit");
  check((await video.innerText(".visit")).includes("In person"), "the follow-up starts in person");
  await video.fill(".composer__input", "I have no way to get there. Could we do it by video instead?");
  await video.click('button:has-text("Send")');
  await video.waitForSelector(".visit--video", { timeout: 60000 });
  check(
    (await video.innerText(".visit")).includes("Video visit"),
    "the patient's screen shows the visit become a video visit",
  );
  await shot(video, "9-video-visit", { fullPage: true });
  await page.waitForSelector('.slot--video:has(.badge:has-text("live guest"))');
  check(true, "the coordinator's sheet marks the live guest's video visit");
  await shot(page, "10-after-the-video-visit", { fullPage: true });

  await browser.close();
  if (problems.length) throw new Error(`Browser errors:\n${problems.join("\n")}`);
  console.log("\nThe walk-through passed with no browser errors.");
}

main().catch((error) => {
  console.error(`\n${error.message}`);
  process.exit(1);
});
