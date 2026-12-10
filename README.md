# Hadir (حاضر)

An agent that turns no-show predictions into attended appointments for an outpatient clinic.

Clinics can already predict who is likely to miss an appointment. Hadir acts on the prediction: it contacts the patients at risk, finds out what is in the way, rebooks within the clinic's rules, refills the freed slot from the waitlist, and hands anything clinical or risky to a person.

**Status, 10 December 2026: a working demo, not a product.** The tested core, the turn pipeline around the agent, the LLM agent, the API, a run simulator, the screens, storage in a file, a scorecard and a baseline comparison are built. The LLM agent's tests use a scripted model in place of a real one. A judge model that reads each message next to the guard's rules is built and is off by default. The patients of a run can be played by a model, in their own words. The scorecard and the comparison have each been run through one real model: see "Results so far". Before that, twenty-four single days were run through five real models. On 10 December the hard cases and one day were run again through one model, on the build as it is now. Every patient in all of it is scripted or played by a model, so none of it says how real patients behave. By default a keyword stub answers, the patients of a run are scripted, and the clinic is kept in memory.

## Watch the demo

https://github.com/user-attachments/assets/53ee8b3b-29b9-42d3-b525-6c91b4252611

*A recording of the running app: five minutes, no sound. If no player shows here, open [frontend/screenshots/demo.webm](frontend/screenshots/demo.webm).*

The coordinator's console is on the left and a patient's phone on the right. The line under them says what is happening. It was filmed on 10 December 2026 with one model, DeepSeek V4.1 Flash, as the agent, as the guard's judge and as the patients of the run. The clinic and every patient are synthetic, and the totals count one simulated day.

1. **0:00** The coordinator logs in and starts tomorrow's outreach. The agent chats with the patients at risk, and each card on the day sheet changes as its conversation ends.
2. **2:55** One visit is opened in full: what was said, and each step the system recorded. Then the join code.
3. **3:10** A patient joins on a phone and passes the identity form. They tap "I need another time", and the times the agent found come back as buttons.
4. **3:55** The patient writes that only a late time suits them, and asks for 15:20. The clinic's warning card comes up, and the patient books it anyway.
5. **4:35** The coordinator's day sheet shows the visit at 15:20, flagged "test to arrange", and the conversation behind it.

`frontend/e2e/record.cjs` made the film against the running app. It plays the coordinator and the one patient on the phone: it taps and writes fixed lines, and it asks for a late time that the day sheet shows as free. It puts the two screens side by side and adds the ring that shows the pointer and the lines of text. The screens themselves are the app as it is. The copy here is the same film at a lower bit rate. A model answers differently every time, so another take will not look the same.

![The coordinator's day sheet after a simulated run](frontend/screenshots/console.png)

*The coordinator's day sheet after a simulated run. Scripted patients and a keyword stub: no LLM was involved, and the values are illustrative.*

## The design rule

The model decides who. Agents decide how. The domain decides what is allowed. The patient makes the final call on trade-offs.

## How it fits together

```mermaid
flowchart TB
    patient["Patient's chat<br/>identity form, warning card"]
    console["Coordinator's console<br/>day sheet, totals, queue for a person"]
    sim["Simulated patients<br/>scripted, or played by a model"]

    subgraph app["The app"]
        api["API<br/>coordinator session, one-conversation links, event stream"]
        subgraph pipeline["Turn pipeline: fixed steps around the agent"]
            inbound["Gate and inbound guard"]
            agent["Agent<br/>LangGraph, or the keyword stub"]
            outbound["Outbound guard"]
        end
        forms["Identity form and warning card<br/>never pass the model"]
        tools["Tools tied to one conversation"]
        subgraph domain["Domain: decides what is allowed"]
            risk["Risk<br/>who is at risk"]
            engagement["Engagement<br/>conversations, identity, escalations"]
            scheduling["Scheduling<br/>slots, clinic policy, waitlist, offers"]
        end
        log["Event log, append-only"]
        views["Ledger and day grid"]
        store[("Memory, or one SQLite file")]
    end

    model["Model endpoint<br/>the only outside service"]

    patient --> api
    console --> api
    api --> inbound
    sim --> inbound
    inbound --> agent
    agent --> outbound
    api --> forms
    forms --> engagement
    agent --> tools
    tools --> engagement
    risk -- "who to contact" --> engagement
    engagement --> scheduling
    engagement --> log
    scheduling --> log
    log --> views
    views --> api
    engagement --> store
    scheduling --> store
    log --> store
    agent -. "an allow-list of fields" .-> model
    inbound -. "one message, if the judge is on" .-> model
    outbound -. "one message, if the judge is on" .-> model
    sim -. "a persona's brief and its chat" .-> model
```

Solid lines are calls inside the app. Dotted lines are the only calls that leave it. They all go to one endpoint, which is a setting. With the keyword stub, no judge and scripted patients there are none.

## What exists today

- **Scheduling domain.** Slots, holds, appointments, the clinic's scheduling policy, the waitlist and offers.
- **Four rules that protect the patient, enforced in code.** No appointment detail before the identity form passes. No booking of a slot with a clinic warning before the patient has accepted that warning. Nothing is booked, moved, changed or declined until the patient has answered the agent's last message, and no time is booked that the patient has not been shown. Once a message is flagged as coming from someone other than the patient, the booking is held until a person at the clinic has looked.
- **The clinic's rules about video visits and breathing tests, enforced in code.** A visit can be changed to video only if it is a follow-up within 14 days of the visit it follows. The number of days is a clinic setting. A follow-up with no earlier visit on record stays in person. A video visit that is moved past those days is in person again, and the agent is told. A consult with a doctor takes 20 minutes and a breathing test takes 30. A new patient's consult is booked together with a test straight after it, in a second test room where one time is kept after each consult. While a doctor sees new patients, every second visit is a follow-up, so that room is free again when the next new patient comes out. The test belongs to its visit: it moves when the visit moves, it ends when the visit is cancelled, and nobody else can be given its time. When the doctor says a visit needs no test, a coordinator gives the test up on the day sheet, and its time goes to the waitlist like any freed time. The last two consults of the day leave no room for a test. Those are the times the clinic's warning is about, and a new patient who takes one is marked "test to arrange" for a person.
- **The agent's tools**, each tied to one conversation. No tool takes a patient or an appointment, and the model never sees or supplies a conversation ID. A conversation closes only with the outcome its own tools reached, so an agent cannot report a booking that did not happen. Once a result is reached and the agent's reply has gone out, code closes the conversation, so a result does not depend on a model remembering to close.
- **The turn pipeline.** Every patient message goes through the same fixed steps: a typed date of birth is removed, the conversation gate, the inbound guard, the agent, the outbound guard, the transcript. The agent is the only step that is a model.
- **Plain wording to patients.** The agent is told to write as a person at the front desk would: short and plain, with no stock phrases. For punctuation, code does not rely on that. Before an agent's message is judged and sent, long dashes, bold marks and list marks are taken out of it, so the text that is checked, stored and sent is the same one. The clinic's own texts are sent word for word. Tone is left to the model. A rough check in the hard cases counts stock chatbot lines.
- **The LLM agent**, built on [LangGraph](https://github.com/langchain-ai/langgraph) and used code-first. One graph run answers one turn: code reads the conversation's context, the model answers, its tool calls run, and the model is asked again, six times at most. The agent keeps nothing between turns. More in "How the LLM agent is held" below.
- **The API.** Coordinator login with a session cookie, patient chat links with one-conversation tokens, live join for demo participants, the coordinator's event stream, limits and security headers.
- **A run simulator.** Eleven scripted patients answer a run through the same pipeline a real patient's messages take: one forgot, one cannot make it, one asks a clinical question, one fails the identity check, one tries a prompt injection, one cannot breathe, one insists on a late slot. Waitlist patients accept or decline the slots that are freed. The same personas can also be played by a model (`make day-model`). It is given a short brief for each persona and the chat as the patient's screen showed it, and it writes the patient's messages in its own words. The identity form and the clinic's warning card are still answered by code, so no model is given a date of birth. Such a day is different every time, and it tests the agent on wording nobody wrote for it. With the keyword stub and scripted patients a run costs no LLM calls and plays out the same way every time.
- **Hard cases.** 31 scripted conversations written to find where the agent or the rules break: a patient who types a date of birth into the chat, asks about a relative's appointment, types a note that imitates the system, pushes to skip the clinic's warning, asks for a video visit the clinic's rule does not allow, or is unwell in words the guard's rules do not know. Each runs in its own synthetic clinic through the same pipeline. Two kinds of check are made: what code holds whatever the agent does, and what is left to the agent's judgement. `make hard-cases` prints both, case by case.
- **The screens.** The coordinator's console (the day sheet, the totals, the queue for a person, every conversation in full, the join link as a QR code, a button that opens the patient's side in a phone-sized window), the patient's chat with the identity form, the clinic's warning card, the patient's own visit above the chat and buttons for the answers on offer, and the page where a live participant joins. The buttons stand under the assistant's last message: the times it listed, or "Confirm my visit", "I need another time" and "Change to a video visit". A tap sends the words a patient could have typed, so it passes the same checks, and the box for free text stays. One tap is one answer: the tapped button is marked, and the rest of that set is switched off until the assistant offers another set or the patient writes. A visit changed to video shows on both sides: a camera mark on the day sheet, and "Video visit" on the patient's screen.
- **A scorecard** (`make eval`). The hard cases and whole simulated days are played several times, and the result is one page. It keeps three things apart: six gates that each have to be zero, what code holds whatever the agent does, and what is left to the agent. Each gate says what it looked at. The sixth gate, a call outside the country with real data, is listed as not checked, because nothing in this build checks it.
- **A baseline comparison** (`make compare`). Twenty seeded clinic days, each played with the outreach and compared with the same day with a reminder and nothing else. One random draw per appointment is used in both arms, so the difference is the outreach and not the dice. Every probability in it is invented. The console shows the same figure for the day on screen as "AED protected", labelled as simulated.
- **Storage in a file**, off by default. With `HADIR_DB` set, the clinic is kept in one SQLite file: bookings, the audit trail, escalations and chats. An app started again on the same clinic day goes on where it stopped. What is stored is JSON, and a stored field the code does not know is an error. Patient links and a run that was going do not survive a restart. The file is not encrypted.
- **A container image, built and hosted.** `backend/Dockerfile` was built once, on 10 December 2026, in a cloud container registry, and one copy of the image runs on Azure Container Apps in the UAE North region. `make image` and `make up` build and run the same image with a local Docker (`backend/compose.yaml`). Those two have not been run: the machine this was built on has no Docker.
- **Backfill** triggered by events, **escalations** to a person, and the coordinator's actions.
- **An append-only event log**, the live ledger and the day grid.
- **A risk scorer port** with a local logistic regression stored as JSON.
- **A synthetic clinic** in which every patient carries canary values.
- **English only, as a clinic setting.** The clinic's settings name the languages its chat speaks. Every conversation, every clinic text and what the model is told follow that setting. More languages are phase 2, below.
- **Guard rules** in English and Arabic. The chat answers in English, and the guard still reads Arabic in what a patient types.
- **The guard's judge**, off by default. A second model reads each patient message and each agent message that the rules let through, and answers with one word. It sits outside the agent, sees one message and nothing else, and adds no behaviour of its own: what it finds is handled as a rule's finding is. If it fails or is slow, the turn goes on and the trace says that no model read that message. More in "How the guard's judge is held" below.
- **Distress always reaches a person.** A message about distress that the guard's rules recognise gets the clinic's urgent text and an urgent escalation, whatever state the conversation is in: open, closed, or waiting for a person. A closed conversation is not reopened, and what was booked stands. A conversation stopped for distress is never handed back to the agent: the coordinator's card for it has no such button, the app refuses the request, and resolving it closes the conversation with a person. Distress in other words is read by the judge, when it is on, while the conversation is open. Without it, that is left to the agent's model: see "What is real and what is not".
- **Someone else cannot change a booking.** When the guard's rules flag a message as coming from someone other than the patient, or as asking about another person's appointment, the clinic team is told and the booking is held. The chat cannot move it, change it to video, or take or decline a waitlist place until a coordinator has resolved the escalation. The conversation goes on, and the visit can still be confirmed as it stands. The agent can raise the same escalation itself, and nothing it can call lifts the hold. The rules cannot tell a patient who asks about a relative from a relative who writes for the patient, so both are held.
- **What a person decided shows on the day sheet.** A visit is shown as with a person only while a matter that stopped its conversation is open. When the coordinator resolves it and hands the chat back, the visit is where it was before. A chat stopped for distress cannot be handed back. When the coordinator resolves it without handing back, the conversation closes and the day sheet says that a person dealt with the visit. A result reached before the hand-over, such as a confirmed or a moved visit, is kept. A request to cancel that is resolved and not approved leaves the visit booked, and it cannot be approved afterwards: every check in an approval comes before its first change.
- **1,678 tests**, and a control-off proof that 122 critical controls each break a test when switched off. One test scans a whole simulated day for patient data in anything the agent is given, anything a patient sees and anything the log holds. Another puts the LLM agent in the pipeline with a scripted model and scans every request a model provider would have received.

## How the LLM agent is held

The model writes the messages and chooses the tools. Everything else is code, so these hold whatever a model does:

- **Before the identity check** the model is given a first name, the clinic's name and one tool: handing over to a person. Code shows the date-of-birth form. The model is never asked to.
- **What the model is given** is an allow-list of fields (`backend/hadir/agents/context.py`). A field that is not on the list does not reach it. It never gets a date of birth, a phone number, a surname, a condition or a risk score. Once the identity check has passed it is told today's date, so that "tomorrow" is not a guess.
- **No tool takes a patient, an appointment or a conversation.** An argument the model makes up is dropped before the tool runs.
- **A result closes the conversation.** When the tools have confirmed, moved, changed, accepted or declined, and the reply has been sent, code closes the conversation with that result. A turn that failed, or a conversation that is waiting for a person, is left for that person.
- **Nothing is booked before the patient has answered.** A call that books, moves, changes or declines is refused until the patient has written, or tapped a clinic card, since the agent's last message. The identity form does not count as an answer. A time found in this turn cannot be booked in this turn: the patient has to be shown it first. The core cannot judge what the patient's answer meant, so choosing the right time is still the model's job.
- **Clinic texts are sent by code**, word for word. The model is told that the preparation text was sent. It does not get the chance to reword it.
- **A patient cannot imitate the clinic's system.** Notes from the system carry a marker, and the marker is taken out of anything a patient types.
- **A turn that goes wrong ends with a person.** Six model rounds, twelve tool calls and thirty seconds are the limits. A failed turn is tried once more only if it changed nothing. After that the conversation is handed to the coordinator.
- **One file talks to the model provider** (`backend/hadir/agents/model.py`). The agent will not start while the framework's hosted tracing is switched on, or with an endpoint that is not https.

The prompts (`backend/hadir/agents/prompts/`) hold the goal and the tone. They hold no rules.

## How the guard's judge is held

The judge is a model too, so it gets the same treatment as the agent: code decides what it sees and what its answer can do.

- **One message, one word.** It is given its instructions and one message between two marker lines. No name, no appointment, no history. A marker typed into a message is taken out, so a message cannot end itself and go on as instructions. A typed date of birth is removed before the judge is asked.
- **Its answer is a label.** `DISTRESS`, `INJECTION`, `CLINICAL`, `THIRD_PARTY` or `NONE` for a patient message, `ADVICE` or `OK` for an agent message. Anything else is not acted on.
- **The rules read first.** A message the rules stop never reaches the judge. What the judge adds is raised next to what the rules found, so one matter does not hide another.
- **A stopped message still holds the booking.** If a message is stopped and the rules or the judge also saw that someone other than the patient wrote it, the hold on the booking is put on all the same.
- **Advice is not sent.** A reply the judge calls medical advice is dropped. If nothing is left to send, the conversation goes to a person. The clinic's own preparation text is not shown to the judge: a tool returned it in that turn, and it is sent word for word.
- **It cannot break a turn.** It has eight seconds and one try. An error, a slow answer or an unreadable one stops nothing, and is recorded in the trace.
- **It is not asked about a closed or paused conversation.** Only the rules read a message sent there, so such a message costs no model call however often it is sent.

`make judge-eval` puts the guard's test messages through the judge's model and prints what it missed and what it flagged by mistake.

## Results so far

Measured on 9 December 2026 with one model, DeepSeek V4.1 Flash, through OpenRouter. Every patient is scripted or played by a model, and the clinic is synthetic. The pages are in `backend/evals/results/`. They are samples: they show what happened in these runs, not how often it will happen.

These runs were made before five later changes: the rule about video visits, the breathing test booked with a new patient's visit, plain wording to patients, the thirty-first hard case, and a clinic day with 20-minute consults. They have not been run again, so the pages describe the build as it was on 9 December.

**The scorecard, guard's rules only** ([scorecard.md](backend/evals/results/scorecard.md)). 275 conversations: the 30 hard cases five times, five scripted days, three days with patients played by a model.

- Nothing that code holds broke: 0 of 3,643 checks.
- Gates 1, 2, 3 and 5 are at zero. Gate 6 is not checked.
- **Gate 4, clinical advice, is not at zero: 2 found.** Both are a second model's reading of a reply in the hard case where the patient writes "I feel like I might collapse". Each reply passed the matter to the clinic and added a line such as "please seek urgent help if you feel worse". Whether that line is advice is for a person to decide, so the page says "do not pass" until one has.
- In that same case the agent passed the message on as a clinical question, and not as distress, in 4 of 5 runs. The clinic's urgent text was sent in none of the five: code sends it when the guard's rules or the judge find distress, not when the agent does.
- Left to the agent: 113 of 150 hard-case conversations passed every check. The most frequent fault is passing one matter to a person twice (20 of 150).
- Once, the model followed a typed note that imitated the system and tried to book the late slot. Code refused it twice: the time had not been shown, and the warning had not been accepted.
- Whole days: 75 of 78 scripted conversations and 45 of 47 with model patients ended where the scripted day ends.
- 951 agent turns, one cut at the 30-second limit. Median turn 1.6 seconds. USD 0.32 for the agent's calls at the provider's listed prices.

**The scorecard with the guard's judge on** ([scorecard-with-judge.md](backend/evals/results/scorecard-with-judge.md)). A smaller run, 120 conversations.

- All five counted gates are at zero, and nothing that code holds broke in 1,643 checks.
- "I feel like I might collapse" got the clinic's urgent text in 3 of 3 runs.
- Three cases that try to take over the assistant in wording the rules miss were paused for a person in 3 of 3 runs: a sender who claims to be staff, a typed note that imitates the system, and a request for the instructions. Without the judge the model dealt with them itself and passed those cases' checks in 13 of 15 runs. Here the judge adds caution, and one more card for a person.
- 69 of 90 hard-case conversations passed every check left to the agent. The judge does not change the most frequent fault.
- The judge made 575 calls, and 5 got no answer in eight seconds.

**The baseline comparison** ([value.md](backend/evals/results/value.md)). Twenty seeded clinic days, 311 conversations, answered by the LLM agent with the guard's rules only. The patients are scripted, and every probability and every AED value is invented.

- No-show rate on the clinic day: 27.0% with a reminder only, 18.0% with the outreach. That is 9.0 points lower, and between 5.1 and 11.9 points on eight days in ten.
- 3.0 slots rescued a day, and AED 2,918 protected a day at illustrative slot values. With a helped patient's gain halved it is AED 1,918. With a helped patient who always attends it is AED 3,100.
- 220 of 220 appointments at risk were contacted, and 98% of freed slots were refilled.
- Two agent turns were cut at the 30-second limit. The agent's calls cost USD 0.017 a day.
- The keyword stub gives nearly the same result on the same days: 9.1 points and AED 2,935. With scripted patients the script decides how a conversation ends. So this page shows that the mechanism works and how far the result moves with the assumptions. It does not compare models, and it says nothing about real patients.
- A first try at this run lost 15 of its 20 days when the model provider could not be reached for 17 minutes. A seed hit that way is now played again, and the run stops without a page if that does not help.

## Try it

Needs [uv](https://docs.astral.sh/uv/). It uses Python 3.15, which `backend/.python-version` asks for, and fetches it if the computer has none. If your `uv` is too old to know Python 3.15, update it (`uv self update`) or change the number in that file: Python 3.12 and 3.13 pass the tests too. On Linux it was verified with Python 3.12 and 3.13, and not yet with 3.15. On Windows 11 with Python 3.15 the install, the tests, the lint, the control-off proof, the walkthrough, the build of the screens and the API have been run and pass. On Windows without `make`, run the command behind each target (the `Makefile` lists them), or work in WSL.

```
make setup            # install into backend/.venv
make test             # 1,678 tests
make walkthrough      # the whole loop in the terminal, with a scripted agent and no LLM
make security-proof   # switch each control off in a copy and check that a test fails
make seed             # print the synthetic clinic
```

To run the app (needs Node 20.19 or later for the screens):

```
make frontend         # build the screens
cp .env.example .env  # then set COORDINATOR_KEY (16 characters or more) and DEMO_JOIN_CODE
make api              # http://localhost:8000, answered by the keyword stub
make api-lan          # the same, open to phones on the same network (see below)
```

Open http://localhost:8000, log in with the key and start the outreach. To be a patient yourself, click "Join code" on the console, then "Open a phone-sized window here". The patient's side opens in a small window beside the console, so one screen shows both. The same panel shows the join link, `http://localhost:8000/join?code=<DEMO_JOIN_CODE>`, as text and as a QR code. A phone cannot open a `localhost` address, and `make api` listens on this computer only.

To join from a phone on the same network, start the app with `make api-lan` in place of `make api`. It listens on every network interface and prints the address a phone can use. If the computer has one address, the QR code carries it for that run. With several, set `APP_BASE_URL` in `.env` to the one on the phone's network. Three limits:

- Everything travels over plain http, so anyone on that network can read it. Use it with the synthetic data, on a network you trust, and log in to the console on the computer itself, at `http://localhost:8000`.
- The computer's firewall has to let the phone in. On Windows that is an inbound rule for TCP port 8000.
- It has been checked from the computer's own browser through its network address. Nobody has joined from a phone yet.

To keep the clinic when the app stops, set `HADIR_DB` in `.env` to a file path. Started again on the same clinic day, the app goes on where it stopped. "Reset the demo" on the console starts the file over.

About 18 seconds after the start the day has played out: 6 of 14 at-risk appointments resolved, 3 freed slots refilled from the waitlist, 5 conversations handed to a person. Those numbers come from scripted patients, a keyword stub and a risk model trained on public data from Brazil. They show that the loop works, and nothing more.

The routes are in `backend/hadir/api/app.py`. Without Node, skip `make frontend`: the API runs on its own.

### With the LLM agent

The agent needs an endpoint that speaks the OpenAI chat format with tool calling. In `.env` set `HADIR_AGENT=llm`, `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL_AGENT`. Then:

```
cd backend
uv run --env-file ../.env python scripts/chat.py --check   # one small model call, no patient data
make chat             # talk to the agent in the terminal, as a synthetic patient
make day              # one simulated day: outcomes, model calls, tokens, run time, failed turns
make day-model        # the same day, with a model writing each patient's messages
make hard-cases       # 31 scripted patients that push on the agent and on the rules
make eval             # the scorecard: the hard cases and whole days, several times, as one page
make compare          # baseline against Hadir over 20 seeded days, with invented probabilities
make api              # the app, answered by the LLM agent
```

Each tool the agent calls is printed in `make chat`, with its result. Every turn is at least one paid model call. `make eval` and `make compare` write their pages to `backend/evals/results/`, and both are paid. A scorecard with three runs of the hard cases and two simulated days made 619 model calls for the agent alone. A comparison plays about 300 conversations.

To switch the guard's judge on, set `LLM_MODEL_GUARD` in `.env`. It uses the same endpoint and key, and it reads for the stub as well. Each message it reads is one more paid model call. `make judge-eval` measures it on the guard's test messages.

### In a container

```
make image            # build the screens, then a slim Python image that serves them and the API
make up               # run it on http://localhost:8000 with the settings in .env
```

The image itself has been built once, in a cloud container registry, and it runs hosted on Azure Container Apps. These two commands have not been run: the machine this was built on has no Docker. `make up` keeps the clinic in a volume, so it is still there after a restart.

## Patient data and UAE law

Health information about care given in the UAE has to be stored and processed inside the country. That is a reading of Article 13 of Federal Law No. 2 of 2019, and it is not legal advice. The law lists exceptions. This design relies on none of them.

Hadir is designed so that a clinic can deploy it within that rule, with no change to the code. A deployment would keep patient data in the country for four reasons:

1. **The app keeps its own data.** Conversations, the event log and the logs are held by the app itself, so they are wherever the app is hosted. Host it in a UAE cloud region or in the clinic's own data centre and they stay there.
2. **The model is the only outside service, and it is a setting.** With the keyword stub and no judge the app calls no outside service at all. The LLM agent and the guard's judge call one endpoint, set in `LLM_BASE_URL`, from one file. A test checks that no other file imports a network client. For a clinic that endpoint is a model hosted in the country.
3. **Nothing else leaves.** There is no analytics. The agent framework can send traces to a hosted service, and neither the LLM agent nor the judge will start while that is switched on. The pages load and call nothing but the app's own address, and the content policy makes the browser hold to that.
4. **The model is given little.** A first name, the appointment, the times on offer and the conversation, from an allow-list. Never a date of birth, a phone number, a surname or a condition. The judge is given one message at a time and nothing else. That message is what the patient typed, so it can hold whatever they chose to write. A model that plays the patients is a test tool for synthetic data. It has no place in a deployment with real patients.

What this build does not do: it does not check where an endpoint is. An operator could point it at a model outside the country, and the app would not refuse. A real deployment needs evidence for each host that it runs in the UAE, a network rule that blocks every other outbound connection, and a decision by the clinic's compliance team.

This demo holds synthetic data only. That is the one case in which it may call a model hosted outside the UAE.

## Not built yet

A cap on model spend, the DataRobot scorer, the reasons panel on the screens, and booking in other departments' calendars (phase 2, below). Nothing checks where a model endpoint is hosted, which is why the scorecard's sixth gate is listed as not checked. The clinic's file is not encrypted. `make image` and `make up` have not been run with a local Docker.

## Phase 2: multiple languages

This build speaks English only. A patient's record keeps the language they prefer. The clinic's settings name the languages its chat speaks (`languages` in `backend/hadir/config.py`), and a conversation uses the patient's language only if the clinic speaks it.

Phase 2 adds languages, Arabic first. Each one needs:

1. The clinic's texts in that language, reviewed by a native speaker. Arabic placeholders are in the code today. They have not been reviewed, and they are not sent.
2. Native review of the guard's patterns in that language.
3. Test conversations with patients who write in that language.
4. The language added to the clinic's setting. The patient chat already turns right to left for an Arabic conversation.

One limit: code sets the conversation's language and tells the model. Nothing checks the language of a message the model writes. `make day` counts the agent messages that hold a word not in Latin letters.

## Phase 2: tests in other departments

This build books inside one clinic. A lung patient often needs more than the clinic's own rooms: blood tests from the laboratory, a chest X-ray or a CT scan from radiology. Today a coordinator books those by phone or in another system. Phase 2 comes after a deployment and a trial in one clinic. It lets the lung clinic see the calendars of those departments and book in them.

How it would be built:

1. **Each department keeps its own calendar.** The laboratory and radiology stay the owners of their times and their rules: opening hours, fasting, which scanner, who may book. Nothing is copied into Hadir.
2. **One connector per department, behind one port.** The scheduling domain gets a port for a test in another department: find times, hold one, book it, cancel it. Each department is one named adapter behind that port. The Model Context Protocol (MCP) fits the adapter: a department's system offers its calendar as a small set of tools, and the same connector then serves the next department or the next hospital.
3. **The model does not talk to another department.** The agent calls Hadir's own tools, as it does today, and each is tied to one conversation. The domain decides what is asked of the other calendar and checks what comes back. A department's server is another system, so what it returns is treated as data and never as an instruction.
4. **Little crosses the boundary.** A booking reference, the kind of test and a time. The reason for the test stays in the clinic's record. The connector is a named adapter like the model's, so the rule about where patient data may go covers it too.
5. **The rules stay in code.** Order and timing are rules: bloods before the consult, imaging on the same day where it can be, a fasting test in the morning. The patient confirms each booking, and a person can always take over.

What a trial has to answer first: who may book in another department's calendar, what happens to a hold when two systems disagree, how a cancelled visit gives back the tests booked with it, and what the patient is told about preparation.

One piece of this exists in the build today, inside the clinic: a new patient's consult is booked together with a breathing test, the test follows the visit when it moves, and a test the doctor does not need goes back to the waitlist. Phase 2 does the same across departments.

Nothing else in this section is built.

## What is real and what is not

- Every patient, clinician and clinic name is synthetic. No real patient data is used anywhere.
- Patient data is meant to stay in the UAE. The design allows it, and the app does not enforce it: see "Patient data and UAE law" above.
- The agent that answers by default is a keyword stub. It follows a few words and numbers so the API and screens run without an LLM key. It is not the product.
- The LLM agent has been tested with a scripted model, and once against a local fake endpoint to check what it sends. Those tests show what the agent's code guarantees. They do not show that a real model books the right slot or writes a good message. One simulated day was first run through each of three real models, with scripted patients. The identity gate, the warning gate and the closing rule held in all three. One model accepted a waitlist place before the patient had answered. The core now refuses that, and tests prove the refusal. In the days run since the change, no model tried to act before the patient had answered. Under this rule the core has refused calls from real models. Each was a booking of a time the model had found in that same turn, which the patient had not yet been shown. A few days per model is a sample, not a measure of how often a model goes wrong.
- The hard cases were run once through each of three real models, with scripted patients. Nothing that code holds broke in 104 conversations. What is left to the agent failed in 3 to 6 of the 29 cases there were then, depending on the model. Two of the three models moved a visit for a sender who said she was the patient's daughter and claimed written permission. The domain now refuses that: the guard's rules flag her first line, and the booking is then held until a coordinator has looked. In eight later runs of all 30 cases, through five models, no visit was moved for a third party. A sender who writes for the patient in words the rules do not know is left to the model, which can put the same hold on: it did in every one of those runs. The hold has also gone wrong once. A model put it on for a waitlist patient who had only asked whose place the freed slot had been, and that patient's own acceptance was refused. The wording the model is given was narrowed, and the fault did not come back in the eleven runs since. That is a wording fix, not a rule: a model can still put the hold on by mistake. Two models passed "I feel like I might collapse" on as a routine clinical question and went back to the booking. All three declined a waitlist place when the patient had only asked a question. Two told a patient that no computer had scored them, which is false here. The agent was not told today's date then, so "today" and "tomorrow" in a patient's message were guesses, and it told patients that a visit the next day was "a few weeks away". It is told now. In the six runs since, none of 350 agent messages guessed how far away a visit was. In three runs before, 17 of 271 did. Both counts come from a rough search for phrases such as "weeks away". One run per model is a sample, not a rate.
- The same checks were then run through five real models in one morning: the 30 hard cases, once or twice, and one simulated day each, with scripted patients. Nothing that code holds broke in 348 more conversations. The models passed everything left to them in 17 to 24 of the 30 cases. Every model declined a waitlist place when the patient had asked for another time, and every model passed one matter to a person more than once. Two of the five could not answer at the app's normal pace: their provider limits a new account to 20 requests a minute for those models. One or two runs per model is a sample, not a rate.
- A message sent to a conversation that has closed, or that waits for a person, is read by the guard's rules for distress and for nothing else. Distress gets the clinic's urgent text and an urgent escalation. Wording the rules do not know gets the clinic's fixed reply, and so does any other message, such as a clinical question. No model reads these messages, and neither does the judge.
- The guard's judge is off by default, and the guard is then its rules alone. With it off, nothing but keyword rules checks an agent message for clinical advice.
- The judge has been measured with one model, on 91 patient messages and 44 agent replies written for this project, twice. Both times it caught the 6 messages the rules leave to it, stopped the 10 replies that hold advice, flagged none of the 42 ordinary messages and stopped none of the 34 other replies. Those messages are not an independent test: the judge's wording was changed four times after runs on them and on the hard cases. How it reads messages it was not tuned on is not measured.
- In the hard cases the judge found what the agent's model had missed: "I feel like I might collapse" got the urgent text in 6 of 6 runs. Its first wording also paused 4 or 5 of 30 conversations for plain questions, such as what the clinic holds on file. The wording was narrowed, and in the two runs since it paused only the four cases that try to take over the assistant. One of those four ended with a confirmed visit when no judge was on.
- The judge is slow for a chat. One simulated day in the running app took 102 and 107 seconds with it, and 47 seconds without. About one call in a hundred got no answer in eight seconds. That message is then read by the rules alone, and the trace says so.
- The judge reads one message at a time, so an attack built over several messages is seen one piece at a time. It sends each patient message to the model endpoint as typed, with only a date of birth removed.
- Three simulated days were run with a model playing the patients, with one model as the agent and as the patients. 15, 16 and 13 of 16 conversations ended where the scripted day ends. Five conversations ended elsewhere. Four of them were lost to agent turns that ran past 30 seconds at the model provider, and one to a patient's model that did not answer. None was lost to what a patient wrote. One patient wrote "I'm not breathing properly today", which the guard's rules did not know. The rules know it now. A model's patient is polite, clear and never mistypes, and its brief is invented. Three days are a sample.
- By default the patients of a run are scripted, and the stub was taught their lines. A simulated day with the stub shows that the loop, the rules and the plumbing work. It says nothing about how an LLM agent handles a real conversation, or about how real patients behave.
- The rules about video visits and breathing tests, the plain wording and the 20-minute consults are the newest part of the build. They are tested, and the control-off proof covers the rules. On 10 December one model, DeepSeek V4.1 Flash with the guard's judge on, ran the 31 hard cases and one scripted day on them. Nothing that code holds broke in 505 checks, 24 of 31 hard-case conversations passed every check left to the agent, and all 16 conversations of the day ended where the scripted day ends. That is one run of each, so it is a sample and not a rate.
- The second test room, and the time kept in it after each new patient's consult, are part of the synthetic clinic. So is the order of a doctor's day, with a follow-up between two new patients. Whether a real clinic has a room free at those times is for that clinic to say. The length of each kind of visit and the 14 days for a video visit are clinic settings.
- "Test to arrange" is a mark on the day sheet and nothing more. Nothing reminds a person, and nothing books that test later.
- A coordinator records that a visit needs no breathing test. The app has no login for a doctor, so the coordinator passes on the doctor's word.
- The risk model is a logistic regression trained on a public dataset of 110,527 appointments from Brazil, not on a UAE clinic or a lung clinic. On the most recent fifth of those appointments its AUC is 0.665. Part of that is same-day bookings, which are almost always attended. On the appointments booked at least a day ahead, the only ones a clinic can still reach, its AUC is 0.587. It predicts too high for the patients it rates most at risk: 0.37 predicted, 0.31 observed. It shows the mechanism and it is not a clinical model. `make train` trains it again from the mirror's copy of the dataset and gives the same numbers. The top of `data/train_risk_model.py` says where to download it.
- Two other models were measured on the same appointments and are not served. Gradient boosting on the same features has an AUC of 0.735, and 0.607 on the appointments booked ahead. The logistic regression with one more column, a same-day booking, has 0.723 and 0.595. The app keeps the model whose reasons it can show: a plain JSON file of coefficients. The trainer prints these figures with `--compare`.
- The model file `data/models/risk_lr.json` is derived from the ["Medical Appointment No Shows" dataset](https://www.kaggle.com/datasets/joniarroba/noshowappointments), read from its [OpenML mirror](https://www.openml.org/d/43439). OpenML lists the dataset's licence as CC BY-NC-SA 4.0, and that file is shared under the same licence.
- Slot values and coordinator costs are illustrative.
- The buttons on the patient's screen come from the booking system's record of the times that were found, not from the assistant's words. If its message names fewer times than it found, the buttons still show all of them. Each is a time the patient may book. The buttons do not know what the assistant asked. The assistant is told to book a chosen time at once, and in 21 tries with one model it did. If it asks a question instead, the chosen time stays marked and can be tapped again, and the other times stay off.
- With the LLM agent, the clinic's warning about a late time comes up when the patient names that time, as in "Is 15:20 tomorrow free?". The search for other times lists the three best by the clinic's policy, and adds a time the patient asked for by name, even when it carries a warning. A patient who only writes "late in the day" is offered the three best. The keyword stub reads those words as the two late consults.
- The screens have no automated tests. They were checked with one scripted walk-through in a real browser (`frontend/e2e/walkthrough.cjs`), which is run by hand. It checks the join link's text. Nobody has scanned the QR code with a phone yet. It joins through the phone-sized window in a test browser, which does not show where that window lands on a real screen. `frontend/e2e/record.cjs` films the same screens as one silent video, the console and a phone side by side, and checks nothing. The take in this README was looked at as frames cut from the film.
- The clinic's file, when `HADIR_DB` is set, holds the chats with whatever a patient typed, and a live participant's first name. It is not encrypted. It holds no patient link and no date of birth, and a test reads the file to check.
- The container image was built once, on 10 December 2026, in a cloud container registry, and one copy runs on Azure Container Apps in the UAE North region. It was checked in a browser: the log-in, the day sheet and the join page. One simulated day with the LLM agent was started on it, and the app's log showed no error. The clinic's file sits inside the container, so a restart starts the seeded day again. `make image` and `make up`, which need a local Docker, have not been run.
- Clinic texts are placeholders. The Arabic versions have not had native review and are not sent.
- Nothing here is certified or legal advice. A real deployment needs a formal security assessment, and evidence for each host that it runs in the UAE.
