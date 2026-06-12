# Adoption Guide: regression-substrate for a Random Developer

> You have an AI chatbot. You changed the prompt. Did quality drop? This guide walks you through answering that question with statistical rigor — from zero to a verdict in ~30 minutes.

> **Want to skip the explanation?** Jump straight to [`examples/example_chatbot_eval.py`](examples/example_chatbot_eval.py) — a complete, runnable script with 30 questions and 20 gold labels included.

---

## What you need (the checklist)

Before you touch the library, gather these 4 things:

| # | What | Why | Example |
|---|---|---|---|
| **1** | **Your app** — a function that takes a question and returns an answer | The library needs to run your chatbot under both prompt versions | `def ask_bot(question, version): ...` |
| **2** | **An LLM API key** — for the judge (OR write your own scorer) | The judge scores each answer 0-1. The built-in `LLMJudge` uses an LLM to do this | Groq, OpenAI, Anthropic, or any provider |
| **3** | **30+ test questions** — real questions your users ask | The gate needs data. Below 30 it can only catch catastrophes, never SHIP | Pull from your logs, support tickets, FAQ |
| **4** | **20-50 hand-labeled examples** — for calibrating the judge | Without these the gate can't penalize an unreliable judge | You rate 20 answers by hand: "this is a 0.8, this is a 0.3" |

> [!IMPORTANT]
> **The API key is for the JUDGE, not your app.** Your app might use GPT-4, but the judge can use a cheap model like `gpt-4o-mini` or `llama-3.3-70b` via Groq (free tier). They're separate.

---

## The example: Customer Support Bot

You have a chatbot that answers customer questions. You want to change the system prompt from a detailed 500-word version ("v1") to a concise 100-word version ("v2") to save tokens. **Did quality drop?**

### Step 0: Install

```bash
pip install regression-substrate
```

### Step 1: Generate the scaffold

```bash
python -m regression_substrate.template my_eval.py
```

This creates `my_eval.py` with 3 blanks to fill in. Let's fill them.

---

### Step 2: Fill BLANK 1 — Your app function

This is where your chatbot lives. You need a function that takes a question + version and returns the bot's answer.

```python
# ===== BLANK 1: your app =====================================================
import openai

client = openai.OpenAI()  # uses OPENAI_API_KEY env var

PROMPTS = {
    "v1": """You are a helpful customer support agent for Acme Corp. 
    Always be polite, thorough, and specific. Mention refund policies 
    when relevant. Offer to escalate complex issues. Include relevant 
    links. Sign off with your name.""",
    
    "v2": """You are Acme Corp support. Be helpful and concise.""",
}

def run_app(question: str, version: str) -> str:
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.3,
        messages=[
            {"role": "system", "content": PROMPTS[version]},
            {"role": "user", "content": question},
        ],
    )
    return response.choices[0].message.content
```

> [!NOTE]
> **Using Groq instead of OpenAI?** Same pattern:
> ```python
> from openai import OpenAI
> client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key="gsk_...")
> ```
> Groq's API is OpenAI-compatible, so the code is identical.

---

### Step 3: Fill BLANK 2 — Your judge

The judge scores how good each answer is (0.0 = useless, 1.0 = excellent). **This is where you need an LLM API key.**

#### Option A: Built-in LLM Judge (easiest — 2 lines)

```python
# ===== BLANK 2: your judge ===================================================
from regression_substrate import LLMJudge

# Use ANY provider. The judge doesn't have to be the same model as your app.
# Cheap models work fine for judging — you want consistency, not creativity.

# --- OpenAI ---
judge_llm = LLMJudge.from_openai(
    openai.OpenAI(),                    # uses OPENAI_API_KEY env var
    model="gpt-4o-mini"                 # cheap & fast
)

# --- Groq (free tier!) ---
from openai import OpenAI as GroqClient
groq = GroqClient(
    base_url="https://api.groq.com/openai/v1",
    api_key="gsk_your_groq_key_here"    # or set GROQ_API_KEY env var
)
judge_llm = LLMJudge.from_openai(groq, model="llama-3.3-70b-versatile")

# --- Anthropic ---
import anthropic
judge_llm = LLMJudge.from_anthropic(
    anthropic.Anthropic(),              # uses ANTHROPIC_API_KEY env var
    model="claude-haiku-4-5"
)

# --- Any custom provider (Ollama, Azure, whatever) ---
judge_llm = LLMJudge(
    lambda prompt: my_custom_llm_call(prompt)  # must return a string
)

# The score function the template needs:
def score(question: str, answer: str, reference: str | None = None) -> float:
    return judge_llm(question, answer)
```

#### Option B: No API key needed — write your own scorer

If you don't want to use an LLM as judge, write a rule-based scorer:

```python
def score(question: str, answer: str, reference: str | None = None) -> float:
    """Simple heuristic scorer — no API key needed."""
    words = answer.lower().split()
    
    # Does it actually address the question?
    specificity = 1.0 if any(w in answer.lower() for w in ["refund", "reset", "email", "link"]) else 0.3
    
    # Is it a real answer (not just "I don't know")?
    completeness = min(len(words) / 15.0, 1.0)
    
    # Is it polite?
    courtesy = 1.0 if any(w in answer.lower() for w in ["sorry", "happy", "help"]) else 0.7
    
    return round(0.5 * specificity + 0.35 * completeness + 0.15 * courtesy, 3)
```

> [!WARNING]
> Rule-based scorers are **weak proxies**. They can't tell if an answer is actually correct. The calibration step (BLANK 3's GOLD set) will catch this — if your scorer disagrees with humans too often, the gate will refuse to trust it (`JUDGE_INADMISSIBLE`).

---

### Step 4: Fill BLANK 3 — Your test questions + gold set

#### Test questions (30+ for a real verdict)

```python
# ===== BLANK 3: your test questions =========================================
QUESTIONS = [
    {"question": "How do I get a refund?", "reference": None},
    {"question": "What are your support hours?", "reference": None},
    {"question": "I was charged twice, what should I do?", "reference": None},
    {"question": "How do I reset my password?", "reference": None},
    {"question": "Can I change my subscription plan?", "reference": None},
    {"question": "Where do I find my invoice?", "reference": None},
    {"question": "How do I cancel my account?", "reference": None},
    {"question": "Is there a student discount?", "reference": None},
    {"question": "My order hasn't arrived yet", "reference": None},
    {"question": "How do I update my payment method?", "reference": None},
    # ... add 20 more real questions from your logs
]
```

> [!TIP]
> **Where to get questions**: Pull from your actual chat logs, support tickets, or FAQ page. Don't make them up — invented questions won't represent your real traffic. The gate's verdict is only as good as the questions you test on.

#### Gold set (20-50 hand-labeled examples)

This is the **critical** part. You need to manually rate some answers yourself, so the library can measure whether your judge agrees with you.

```python
GOLD = [
    # Run your bot, read the answer, give YOUR honest score 0-1
    {"input": "How do I get a refund?",
     "response": "To get a refund, go to Orders > select the order > click 'Request Refund'. Refunds are processed within 5-7 business days.",
     "human": 0.95},  # Great answer, specific and helpful
    
    {"input": "How do I get a refund?",
     "response": "Contact support.",
     "human": 0.2},   # Unhelpful, too vague
    
    {"input": "What are your hours?",
     "response": "We're available 24/7 via chat, or 9am-5pm PST by phone.",
     "human": 0.9},   # Good, specific
    
    {"input": "I was charged twice",
     "response": "I understand your frustration. I can see the duplicate charge. I've initiated a refund for $29.99 which will appear in 3-5 days. Is there anything else?",
     "human": 0.98},   # Excellent — empathetic, specific, actionable
    
    {"input": "How do I reset my password?",
     "response": "I don't know.",
     "human": 0.0},    # Useless
    
    # ... add 15-45 more. Mix good and bad answers!
]
```

> [!CAUTION]
> **The gold labels MUST be YOUR independent judgment, NOT generated by your judge.** If you use the LLM to score answers and then use those same scores as "human" labels, the calibration is circular (kappa=1.0, error_sd=0) and the library WILL warn you. You'll see:
> ```
> UserWarning: suspiciously perfect calibration — is your gold set independent of your judge?
> ```

---

### Step 5: Run it

```bash
# Set your API key(s)
set OPENAI_API_KEY=sk-...           # for your app AND/OR judge
set GROQ_API_KEY=gsk_...            # if using Groq for the judge

# Run the eval
python my_eval.py
```

### Step 6: Read the output

```
judge calibration: {'kappa': 0.72, 'error_sd': 0.11, 'n_gold': 20, 'threshold': 0.65}

verdict: SHIP
95% CI : (-0.02, 0.15)
note   : snr=1.42, token-noise var=0.0031
```

#### What the verdicts mean

| Verdict | Meaning | What to do |
|---|---|---|
| **SHIP** | v2 is not worse than v1 (statistically confident) | Deploy v2 ✅ |
| **HOLD** | Not enough evidence either way | Add more test questions and re-run |
| **REGRESSION** | v2 is significantly worse | Keep v1, investigate what broke |
| **SHIP_WITH_FLAGS** | Overall fine, but some question clusters regressed | Check the flagged clusters before deploying |
| **JUDGE_INADMISSIBLE** | Your judge disagrees with humans too much (kappa < 0.4) | Fix your judge or get better gold labels |

---

## How the LLM Judge actually works (under the hood)

```mermaid
sequenceDiagram
    participant You as Your Eval Script
    participant Bot as Your Chatbot
    participant Judge as LLMJudge (cheap LLM)
    participant Gate as regression-substrate

    loop For each question × each version
        You->>Bot: "How do I get a refund?" (using v1 prompt)
        Bot-->>You: "Go to Orders > Request Refund..."
        You->>Judge: Rate this answer 0-1
        Judge-->>You: "0.92"
        You->>You: Store {question, version, score}
    end
    
    You->>Gate: gate(scores_v1, scores_v2, clusters)
    Gate-->>You: SHIP / HOLD / REGRESSION
```

The `LLMJudge` sends a prompt like this to the judge LLM:

```
You are grading how well an assistant answered a user's question.
Consider accuracy, completeness, and helpfulness.
Respond with ONLY a single number from 0.0 (useless or wrong) to 1.0 (excellent). No words.

Question: How do I get a refund?
Answer: To get a refund, go to Orders > select the order > click 'Request Refund'. 
Refunds are processed within 5-7 business days.
Score:
```

The LLM responds with something like `0.92`, and `LLMJudge._parse()` extracts the number. It handles various formats:
- `0.92` → 0.92
- `4 out of 5` → 0.8 (normalizes 0-5 scale)
- `85` → 0.85 (normalizes 0-100 scale)

---

## Cost estimate

For a typical run (30 questions × 2 versions = 60 LLM calls for your bot + 60 calls for the judge):

| Provider (judge) | Model | Cost for 60 judge calls |
|---|---|---|
| **Groq** | llama-3.3-70b | **Free** (free tier) |
| **OpenAI** | gpt-4o-mini | ~$0.01 |
| **Anthropic** | claude-haiku-4-5 | ~$0.01 |
| **Ollama (local)** | any | $0.00 |

The judge is cheap. Your app's model is where the cost lives.

---

## Quick reference: the 3 API keys you might need

| Key | For what | Required? |
|---|---|---|
| Your app's API key | Running your chatbot under v1 and v2 | Yes (you already have this) |
| Judge's API key | Scoring each answer 0-1 | Only if using `LLMJudge`. Can be a different provider! |
| PyPI | Publishing your own library | No — you're a consumer, not a publisher |

> [!TIP]
> **Cheapest path**: Use your existing OpenAI key for both the app AND the judge (just use `gpt-4o-mini` for judging). Or use Groq's free tier for the judge — their API is OpenAI-compatible so you just change the `base_url`.

---

## The complete file (everything filled in)

Here's what `my_eval.py` looks like after filling all 3 blanks:

```python
"""my_eval.py — regression gate for Acme Support Bot prompt change."""
import csv
from openai import OpenAI
from regression_substrate import gate, Judge, LLMJudge, assemble_records

VERSION_A, VERSION_B = "v1", "v2"

# ===== YOUR APP ===============================================================
client = OpenAI()  # OPENAI_API_KEY env var

PROMPTS = {
    "v1": "You are a helpful customer support agent for Acme Corp. Always be polite, thorough...",
    "v2": "You are Acme Corp support. Be helpful and concise.",
}

def run_app(question, version):
    r = client.chat.completions.create(
        model="gpt-4o-mini", temperature=0.3,
        messages=[{"role": "system", "content": PROMPTS[version]},
                  {"role": "user", "content": question}])
    return r.choices[0].message.content

# ===== YOUR JUDGE (uses same client, cheap model) =============================
judge_fn = LLMJudge.from_openai(client, model="gpt-4o-mini")

def score(question, answer, reference=None):
    return judge_fn(question, answer)

# ===== YOUR QUESTIONS (30+) ===================================================
QUESTIONS = [
    {"question": "How do I get a refund?", "reference": None},
    {"question": "What are your support hours?", "reference": None},
    {"question": "I was charged twice", "reference": None},
    # ... 27 more
]

# ===== YOUR GOLD SET (20+ hand-labeled) =======================================
GOLD = [
    {"input": "How do I get a refund?",
     "response": "Go to Orders > Request Refund. Takes 5-7 days.",
     "human": 0.95},
    {"input": "How do I get a refund?",
     "response": "Contact support.",
     "human": 0.2},
    # ... 18 more, labeled by YOU
]

# ===== RUN ====================================================================
def main():
    records = []
    for item in QUESTIONS:
        q = item["question"]
        for ver in (VERSION_A, VERSION_B):
            ans = run_app(q, ver)
            records.append({"input": q, "version": ver, "score": score(q, ans)})

    with open("evals.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["input", "version", "score"])
        w.writeheader()
        w.writerows(records)

    cal = Judge(score).calibrate(GOLD)
    print("judge calibration:", cal)

    sa, sb, cids, meta = assemble_records(records, VERSION_A, VERSION_B)
    dec = gate(sa, sb, cids, judge_error_sd=cal["error_sd"], kappa=cal["kappa"])
    print(f"\nverdict: {dec.verdict}")
    print(f"95% CI : {tuple(round(x, 3) for x in dec.delta_ci)}")
    print(f"note   : {dec.note}")

if __name__ == "__main__":
    main()
```

**That's it.** `pip install`, fill 3 blanks, `python my_eval.py`, get a verdict.
