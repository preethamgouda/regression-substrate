# Examples

## Quick Start: Chatbot Prompt Evaluation

**File:** [`example_chatbot_eval.py`](example_chatbot_eval.py)

A complete, copy-paste-ready example that evaluates whether a shorter chatbot prompt
is as good as the current one. Includes 30 test questions and 20 hand-labeled gold examples.

### What you need

1. **An API key** — either OpenAI or Groq (free)
2. **Python 3.10+**
3. That's it.

### Run with OpenAI (~$0.02)

```bash
pip install regression-substrate openai
set OPENAI_API_KEY=sk-your-key-here       # Windows
export OPENAI_API_KEY=sk-your-key-here    # Mac/Linux

python example_chatbot_eval.py
```

### Run with Groq (FREE)

```bash
pip install regression-substrate openai
set GROQ_API_KEY=gsk_your-key-here        # Windows
export GROQ_API_KEY=gsk_your-key-here     # Mac/Linux

python example_chatbot_eval.py --provider groq
```

### What you'll see

```
Provider: openai
App model: gpt-4o-mini
Judge model: gpt-4o-mini
Questions: 30
Gold labels: 20
============================================================

[1/30] How do I get a refund?
  v1: score=0.92 | To request a refund, please navigate to your Account Settings...
  v2: score=0.85 | Go to Settings > Orders > Request Refund. Takes 5-7 days...

...

============================================================
JUDGE CALIBRATION
============================================================
  kappa:    0.720   (agreement with human labels)
  error_sd: 0.110   (judge noise, propagated into CI)
  n_gold:   20

============================================================
GATE DECISION
============================================================

  VERDICT:  SHIP
  95% CI:   (-0.020, 0.150)
  Note:     snr=1.42, token-noise var=0.0031

------------------------------------------------------------
  → v2 is not worse than v1. Safe to deploy the shorter prompt!
------------------------------------------------------------
```

### Customize for YOUR project

1. Replace `PROMPTS` with your actual system prompts
2. Replace `QUESTIONS` with questions from your real user logs
3. Replace `GOLD` with YOUR hand-scored examples (this is the critical part!)
4. Change the model if needed: `--app-model gpt-4o --judge-model gpt-4o-mini`

### Where the API key goes

```
┌─────────────────────────────────────────────────┐
│  YOUR API KEY (e.g. OPENAI_API_KEY)             │
│                                                  │
│  Used for TWO things:                            │
│                                                  │
│  1. Your chatbot (run_app)                       │
│     → Runs each question through v1 and v2       │
│     → 60 calls (30 questions × 2 versions)       │
│                                                  │
│  2. The judge (LLMJudge)                         │
│     → Rates each answer 0.0-1.0                  │
│     → 60 calls (same 60 answers)                 │
│                                                  │
│  Total: ~120 API calls                           │
│  Cost:  ~$0.02 (gpt-4o-mini) or $0.00 (Groq)    │
└─────────────────────────────────────────────────┘
```

You CAN use different providers for the app and judge. For example, your chatbot
uses GPT-4, but you judge with Groq's free Llama to save money. Just create two
separate clients.
