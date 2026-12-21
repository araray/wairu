# The last ferry · a live Wairu NEXT session

[Terminal guide](next-views.md) · [Play the 42-second GIF](next-views/minuano-live/cais-live.gif) · [Jump to the ticket](#read-the-ticket)

At 23:58 the last ferry left three minutes ago. How long do you wait for the next one? In this session Wairu builds **Cais**, a Python clock for an imaginary service on the Guaíba. The timetable is fictional. The two file edits, test run, ticket and usage figures all come from a single live turn with `openai:gpt-6.2-sol`.

These stills follow the session without animation. The [recording](next-views/minuano-live/cais-live.gif) plays the same terminal output in order, with typing accelerated and waits for the model and reviewer shortened. You can read each frame here at your own pace.

## Start in an empty workspace

[Install NEXT](getting-started.md#install-the-four-next-views) and [configure OpenAI](providers-and-secrets.md) before trying this with a live account. The provider receives your request and relevant tool output. Requests can incur charges. For an offline introduction, try the [guided tours](next-views.md#take-a-guided-tour-without-a-model-account).

Use a new directory under your own scratch space. The recording used Python 3.11 with local time zone data, a disposable profile and a 123-column by 42-row truecolor terminal. No project files existed at launch. The profile set `theme = "dark"` for classic AVUI and left `next_theme` unset. **Minuano** opened automatically.

```sh
mkdir cais && cd cais
wairu-next run --engine lite --provider openai --model gpt-6.2-sol \
  --effort high --record-turns --max-tool-rounds 12
```

If you already saved a different NEXT choice, enter `/theme minuano` for this session. Add `--save` to remember it. The project name Cais is independent of the terminal view of the same name.

## Give the agent a checkable result

Paste the original prompt into the composer. The three times pin down the schedule. The last sentence keeps the program small enough to review in the terminal.

> Build Cais, a tiny Python ferry clock for the Guaíba. In cais.py find the next daily sailing at 06:30, 17:45 or 23:55. Show a pretty ticket with departure, wait and arrival (+25 min). Add test_cais.py with midnight tests. Run unittest and demo 23:58. Standard library only.

![Minuano with the complete three-line ferry request ready to send and the OpenAI route visible](next-views/minuano-live/task.png)

Press **Enter**. The first tool call lists the directory. Watch the heading for **Approval pending**. The condor moves even while Wairu waits for a decision.

## Inspect each change

Four requests needed a decision in this run. Your model may choose a different sequence. Open the pending request with **Alt+R**. Read the target, use **Page Down** to inspect the rest, then **Alt+A** to allow or **Alt+D** to deny. **Esc** takes you back without granting permission.

### 1. Read the rollover rule

In `cais.py` the test is `departure >= now`. Equality matters. A passenger at 23:55 still catches the boat. If today has no remaining departure, the code advances the **date** before combining it with the first departure time. That keeps both the wait and the crossing correct at the end of a month or year.

![First write request showing the proposed file, departure times and start of the next-sailing function](next-views/minuano-live/review.png)

### 2. Ask what the tests could catch

The second write adds `test_cais.py`. Look for two separate boundaries. A passenger can board today and **arrive tomorrow**, or arrive too late to board and **depart tomorrow**. A calculation that compares clock readings alone gets at least one wrong.

![Second file review showing midnight, exact departure and year-end tests](next-views/minuano-live/test.png)

### 3. Read the command before running it

The third request runs `python -m unittest -v`. Review both files before granting execution. Test discovery imports local code. The fourth request runs `python cais.py 23:58`. The transcript shows a separate receipt and exit status for each command. Both exited with status 0.

![The test command awaiting approval with the exact invocation, timeout and output limit](next-views/minuano-live/run.png)

## Read the ticket

The response arrived on 21 December 2026 in Porto Alegre. From 23:58 there are two minutes to midnight and another six hours and thirty minutes to boarding. The ticket shows **06:30 the next day**, a **6 h 32 min** wait and a **06:55** arrival.

![Completed transcript with successful command receipts, five passing tests and the next morning’s Guaíba ticket](next-views/minuano-live/ticket.png)

Run the checks again in the project directory after leaving Wairu with `/quit`. The dates follow the local day in `America/Sao_Paulo`. Check the day change as well as the hour.

```sh
python -m unittest -v
python cais.py 23:55
python cais.py 23:58
```

| Input | Departure | Wait | Arrival |
|---|---|---|---|
| 23:55 | Today at 23:55 | 0 min | Tomorrow at 00:20 |
| 23:58 | Tomorrow at 06:30 | 6 h 32 min | Tomorrow at 06:55 |

All five generated tests passed. A separate check exercised the generated function at every minute of 31 December and compared all 1,440 results with the schedule, including the rollover to 1 January.

## Account for the turn

Press **Alt+U** at the composer. The **Run** tab covers the whole session. Here the single user turn took four Lite calls. The dashboard recorded **25,470 input tokens** and **2,159 output tokens**, with **16,832** of the input tokens read from cache. Wairu estimated **US$0.0443** for this particular run. Provider billing and future runs can differ.

![The Run dashboard shows one OpenAI route, four calls and the input, output and cache totals](next-views/minuano-live/usage.png)

Press **Esc** to return to the ticket. To investigate a longer session, [compare two recorded turns](next-views.md#compare-two-recorded-turns).
