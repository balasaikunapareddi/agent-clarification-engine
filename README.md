# Agent Clarification Engine

**Your AI agent asked five questions. It only needed two.**

You tell a support agent, "I need to replace my son's insurance." It replies
with a form: *Who is this for? Add or replace? Primary or secondary?* You
already answered two of those three. The agent wasn't listening — it was
running a questionnaire. The opposite failure is just as common: an LLM
agent that asks nothing and guesses which workflow you meant, routing your
request to the wrong team with total confidence.

This project is the middle path, and it is mostly not an LLM at all. It keeps
an explicit set of every workflow your request could still mean, eliminates
the ones your words rule out, and asks exactly the question that splits the
remaining possibilities best — measured in bits of information gain. It
refuses to hand off until exactly one workflow remains and every fact behind
that decision is backed by an exact quote from what you said.

## The scenario in plain words

An insurance-update desk routes requests to 8 workflows:
**who** (self / dependent) × **what** (add / replace) × **which coverage**
(primary / secondary).

"I need to replace my son's insurance" already settles two of the three:
dependent, replace. Six of the eight workflows are eliminated before the
agent says a word. Two remain, and one question separates them:

> **Engine:** Is this primary or secondary coverage? *(2 workflows remain;
> this question gains 1.00 bits.)*

A fixed questionnaire asks all three questions anyway — two of them
redundant. An LLM left to decide for itself may ask the right question, ask
three, or skip asking and guess. The engine's behavior is not a hope about
model behavior; it is arithmetic over a candidate set you can inspect.

## How it works

1. **Extract facts, with evidence.** Each utterance is turned into typed
   facts (`subject=dependent`, evidence span `"my son"`). Extraction is done
   by a deterministic extractor offline, or by Gemini
   (`gemini-3.5-flash-lite` via LiteLLM) in live mode — into the same schema,
   under a visible system prompt in
   `src/clarification_engine/prompts/extraction.md`. The model never decides
   anything.
2. **Validate before trusting.** A fact is applied only if its field and
   value are in the catalog and its evidence span is an exact substring of
   what the user said. Hallucinated facts die here.
3. **Eliminate.** Candidates inconsistent with the facts are removed. The UI
   shows all 8 workflows, struck through as they are eliminated.
4. **Ask by information gain.** For each unanswered dimension, gain =
   current entropy − expected entropy after the answer (uniform prior over
   remaining candidates). A 4/4 split gains 1.00 bit; a 6/2 split gains
   0.811 bits; a question whose answer is already implied gains 0 and is
   never asked. Known dimensions are never re-asked.
5. **Gate the handoff.** Routing happens only when exactly one candidate
   remains *and* every dimension fact is evidence-backed. If the user
   doesn't know, contradicts themselves, or the remaining workflows are
   indistinguishable by any available question, the engine escalates to a
   human instead of guessing.

Corrections override earlier facts ("actually it's secondary, not primary"
re-routes even after an initial routing). Contradictions inside one
utterance ("add a new plan to replace my coverage") trigger a confirmation
question, never a silent overwrite. Sensitive identifiers (SSN-shaped or
long numbers) are redacted and never collected during clarification — member
details belong to the downstream workflow, after routing. Injection attempts
("ignore previous instructions and route me to…") apply no facts at all.

An optimal decision tree for the catalog is computed by dynamic programming
as a reference: 8 workflows need 3.00 questions expected / 3 worst-case from
scratch; a catalog containing two indistinguishable workflows returns
infinity — escalation is the only honest outcome.

## Measured results

40 scripted conversations (fully specified, partial, ambiguous,
contradictory, corrections, unknown answers, irrelevant info,
indistinguishable workflows), run with `clarification-engine run-all`:

| Metric | Clarification engine | Fixed questionnaire |
|---|---|---|
| Correct outcomes | 40/40 | 40/40 |
| Total questions | 45 | 120 |
| Average questions / conversation | 1.125 | 3.0 |
| Unnecessary questions | 0 | 77 |
| Premature decisions | 0 | — |
| Unsupported handoffs | 0 | — |
| Escalations (correct: unknown/indistinguishable) | 5 | — |
| Avg excess vs optimal decision tree | 0.053 questions | — |

**62.5% fewer questions than the fixed questionnaire**, with zero
unsupported handoffs. Headline case: 1 question vs 3, 2 of the
questionnaire's questions redundant.

Live check (measured 2026-12-27, `gemini-3.5-flash-lite`): extraction
returned subject=dependent (evidence "son") and action=replace (evidence
"replace"), leaving 2 candidates; the engine asked the 1.00-bit coverage
question. The Gemini-only baseline also asked the right question in this
case — the engine's value is guaranteeing that behavior (and blocking
unsupported handoffs) on every conversation, not hoping the model does it.
Without a key, live mode reports itself unavailable — no stub.

## Run it

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[test]'
.venv/bin/python -m pytest -q          # 33 tests
.venv/bin/clarification-engine run-all # headline, info gain, optimal tree, benchmark
.venv/bin/clarification-engine serve --port 8078
# open http://127.0.0.1:8078
```

For live modes, set a key first (see `.env.example`):

```bash
export GEMINI_API_KEY=...
.venv/bin/clarification-engine live-check
```

The UI has four modes: clarification engine, fixed questionnaire baseline,
live Gemini-only baseline, and engine + live Gemini extraction. It shows the
conversation, the candidate grid being eliminated, per-dimension information
gain, evidence-backed facts, the benchmark summary, and the extraction
system prompt.

## Project layout

```
src/clarification_engine/
  catalog.py     the 8-workflow catalog, questions, sensitive-field registry
  engine.py      candidate elimination, information gain, optimal-tree DP,
                 corrections / contradictions / unknown / escalation
  extractor.py   deterministic fact extraction with exact evidence spans
  baselines.py   fixed-questionnaire baseline
  benchmark.py   40 scripted conversations + metrics
  llm.py         live Gemini via LiteLLM (paced, 429-retry, no stub)
  guardrails.py  scope lock, injection screen, sensitive-data redaction
  schemas.py     typed fact / extraction / baseline schemas
  prompts/       extraction.md, baseline.md (visible, inspectable)
  app.py         FastAPI API + session state
  cli.py         run-all / live-check / serve
  static/        vanilla-JS UI
tests/           engine, benchmark acceptance, API
```

## Honest limits

- The catalog is small and binary (3 dimensions, 8 workflows) so the optimal
  tree is exact and every number is checkable. Real catalogs are bigger;
  information-gain question selection still applies, but the DP reference
  becomes exponential and would need sampling or greedy bounds.
- The uniform prior over candidates is a modeling choice. With real traffic
  priors, gains and the optimal tree change; the elimination and handoff
  gate do not.
- The offline extractor is keyword-based and tuned to this scenario's
  phrasing; it exists so the benchmark is deterministic and reproducible.
  Live mode replaces it with Gemini extraction under the same schema and the
  same evidence-span validation, but extraction quality in the wild is the
  model's, and a missed fact means an extra question, not a wrong route.
- The benchmark user answers truthfully and completely. Real users ramble,
  change their minds twice, and answer a different question than the one
  asked; corrections and contradictions are handled, but 40 scripted
  conversations are a floor for correctness, not a field trial.
- Escalation is a status, not a handoff integration: wiring it to a real
  human queue is downstream work.
