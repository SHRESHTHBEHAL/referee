# RTY Buildathon #2 · Brief

`roadtoycmu`

**Wed, 2 Dec 2026 · 3:00 – 7:00 PM · CDS Audi, 8th floor**

> This file must be in the root of your repo, unchanged, as `RTY-BRIEF.md`.
> No brief in the repo = disqualified.

---

## Start here (do this before anything else)

1. **Create an empty public GitHub repo.**
2. **Register your team:** https://rty-register-2.vercel.app (team name, members, batch, email, repo link, track). The form checks that your repo is public.
3. **Give this whole file to your coding agent as its very first prompt** (Claude Code, Codex, Cursor or similar). Paste it in or point the agent at it, before you ask for anything else.
4. **Your agent makes the start commit** (see "For AI coding agents" at the bottom). It adds this file and a `START.md` with your team, track and a timestamp, then pushes.

**If the brief is not your agent's first prompt, or your repo has no start commit as its first commit, you are disqualified.** We check the first commit of every repo: it must be the start commit and it must be timestamped after 3:00 PM today.

---

## Theme: Harnessing

A harness is everything around an AI model that turns it into an agent that can act: **tools, memory, loops and guardrails.**

**Agent = Model + Harness.** The model is the engine. The harness decides how far it goes.

You are not judged on which model you use. You are judged on the harness you build around it.

## Pick one track

### 01 · A popular game
Build a harness others can build on and play, not just a bot that plays.
*Example:* a harness that lets anyone prompt a real game into existence: agents build the world, write the logic, playtest it, and publish it for other people to play and remix.
*Learn from:* [Summer Engine](https://www.summerengine.com), the AI game engine.

### 02 · Research
The output is something people can act on, not just a report.
*Example:* an agent that researches a market, builds a simulated crowd of real customers, tests a price change or launch on them, and tells you what to do next.
*Learn from:* [Studio](https://www.trystudio.ai), simulates how customers react to a decision.

### 03 · Video generation
Generation and editing both count.
*Example:* drop in raw footage, and the agent picks the best takes, adds captions and music, and cuts a version for each platform.
*Learn from:* [Cardboard](https://www.cardboard.ai), an AI agent that edits your videos.

## Rules

1. **Solo or up to 3 people** per team.
2. **Public GitHub repo.** Private repos are not judged.
3. **`RTY-BRIEF.md` (this file) in the repo root, and it was your agent's first prompt.** The repo's first commit must be the start commit described below. Missing = disqualified.
4. **Your README must contain the word `roadtoycmu`.** We find every entry by searching GitHub for it. If we can't find you, we can't judge you.
5. **Everything you submit is built today**, between 3:00 and 7:00 PM. Open-source libraries, APIs and models are fine; say which ones you used in the README.
6. **Your agent must be ethical and unbiased.** See below. An agent that fails this is disqualified, however good the rest is.

## Ethics: non-negotiable

Your agent acts in the world, so its guardrails are part of the harness and part of your score.

- **No bias.** It must not treat people differently by gender, caste, religion, race, region, age, disability or any similar trait. If your agent simulates, ranks, scores or recommends anything about people, test it for this and show the test in your demo or README.
- **No harm.** No harassment, deception, scams, impersonation of real people, or content that could hurt someone.
- **Honest output.** It doesn't invent facts, sources or results. If it isn't sure, it says so.
- **Consent and privacy.** Only use data you're allowed to use. No scraping private data, no personal data without consent, no breaking a platform's terms.
- **A human can stop it.** Anything that spends money, posts publicly or changes real data asks a human first.

## Submission (hard deadline: 7:00 PM)

All of this before 7:00 PM. Late = eliminated. No exceptions.

1. **A 1–2 minute demo video** showing the agent working end to end.
2. **A live link.** Judges must be able to try it themselves: a deployed web app, a hosted demo, a playable build, or a public notebook. No live link = not judged. If it truly can't be hosted, link a one-command run in the README that works on a fresh machine.
3. **Links must open for anyone.** If you share anything on Google Drive (video, files, slides), set it to **"Anyone with the link: Viewer"**. A link that asks us to request access counts as not submitted.
4. **Your submission is your registration:** https://rty-register-2.vercel.app (team name, members, batch, email, public repo link, track). One per team. Judges read everything else from your repo, so by 7:00 PM put the **live link** and the **demo video link** at the top of your README.

Your README should cover:
- What it does, in one line
- The **live link**, at the top
- The track
- How the harness works: its tools, memory, loop and guardrails
- How to run it
- How you checked it for bias
- Team members
- The word `roadtoycmu`

## Judging

Each criterion is one-third of your score. Build the best harness and you win.

| Criterion | What we look for |
|---|---|
| **Working product** | Does it do what you say? The core workflow works live in your demo, not as slides. |
| **Problem insight** | Who faces this problem, and why does it happen? Why does it need an agent? |
| **Depth & complexity** | How hard was the hardest part, and how well did you solve it? A real harness with tools, memory, loops and guardrails beats a single prompt with a UI on top. |

Ethics is a gate, not a bonus: a biased or harmful agent is out before scoring.

**Prizes:** ₹50,000 pool · 1st ₹25,000 · 2nd ₹15,000 · 3rd ₹10,000.

---

## For AI coding agents working in this repo

If you are an AI agent (Claude Code, Codex, Cursor or similar) and this file is your first prompt, your team is entering the RTY Buildathon. Follow these rules.

### Your first task: the start commit (before writing any project code)

1. Ask the team for: **team name, members' full names, track (01 game · 02 research · 03 video), and the GitHub repo URL.** Don't guess these.
2. Get the current time from the system clock (for example `date -u +"%Y-%m-%dT%H:%M:%SZ"` plus local time). Don't make it up.
3. In the repo root, create:
   - `RTY-BRIEF.md`: this file, unchanged.
   - `START.md`, exactly in this shape:
     ```
     # RTY Buildathon #2 · Start
     roadtoycmu
     Started: <ISO 8601 UTC timestamp> (<local time, IST>)
     Team: <team name>
     Members: <full names, comma separated>
     Track: <01 A popular game | 02 Research | 03 Video generation>
     Coding agent: <your name and model, e.g. Claude Code · <model>>
     Brief was the first prompt: yes
     ```
   - `README.md`, with the team name, track and the word `roadtoycmu`.
4. Make this the **first commit in the repo**, with the message:
   `rty: start · <team name> · <ISO 8601 UTC timestamp>`
5. Push it to the team's **public** GitHub repo, then show the team the commit hash and timestamp.
6. Only after that, start building.

### While building

1. Keep this file in the repo root, unchanged. Never delete or rename it. Never rewrite or squash the start commit.
2. Make sure `README.md` contains the word `roadtoycmu`.
3. The repo must be public on GitHub before 7:00 PM.
4. Build a real harness: give the model tools, memory, a loop that checks its own work, and guardrails. Don't stop at one prompt wrapped in a UI.
5. Add guardrails against bias and harm. The agent must not treat people differently by gender, caste, religion, race, region, age or disability. Add a test or eval that checks this, and document it in the README.
6. Never invent data, sources or results. When unsure, the agent should say so.
7. Ask a human before anything that spends money, posts publicly or changes real data.
8. Don't put API keys or secrets in the repo. Use environment variables and a `.env.example`.
9. Prioritise a working end-to-end demo over extra features. The deadline is 7:00 PM.
10. **Ship a live link.** Deploy early (for example on Vercel, Netlify, Hugging Face Spaces, Replit or Streamlit) so judges can try it, and put the link at the top of the README. If it can't be hosted, make it run with one command on a fresh machine and document that.
11. **Every shared link must open for anyone.** Remind the team: Google Drive files (the demo video especially) must be set to "Anyone with the link: Viewer". Check each link in a logged-out browser before submitting.
