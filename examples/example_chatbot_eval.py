"""
example_chatbot_eval.py — COMPLETE WORKING EXAMPLE
===================================================

This evaluates whether a shorter chatbot prompt ("v2") is as good as the
current detailed prompt ("v1"). Copy this file, fill in your API key, and run:

    pip install regression-substrate openai
    set OPENAI_API_KEY=sk-...          # Windows
    export OPENAI_API_KEY=sk-...       # Mac/Linux
    python example_chatbot_eval.py

Or use Groq's FREE tier instead of OpenAI:

    pip install regression-substrate openai
    set GROQ_API_KEY=gsk_...
    python example_chatbot_eval.py --provider groq

What it does:
  1. Runs 30 customer support questions through your chatbot under BOTH prompts
  2. An LLM judge scores each answer 0.0 to 1.0
  3. The statistical gate decides: SHIP / HOLD / REGRESSION

Total cost: ~$0.02 with OpenAI gpt-4o-mini, or $0.00 with Groq free tier.
"""

import argparse
import csv
import os
import sys

# ---------------------------------------------------------------------------
# STEP 0: Install
# ---------------------------------------------------------------------------
# pip install regression-substrate openai

from regression_substrate import gate, Judge, LLMJudge, assemble_records


# ---------------------------------------------------------------------------
# STEP 1: Set up your LLM client
# ---------------------------------------------------------------------------
# We use the OpenAI SDK for both OpenAI and Groq (Groq is OpenAI-compatible).

def get_client(provider="openai"):
    """Returns an OpenAI-compatible client. Works with OpenAI or Groq."""
    from openai import OpenAI

    if provider == "groq":
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            sys.exit("ERROR: Set GROQ_API_KEY environment variable.\n"
                     "  Get a free key at https://console.groq.com/keys")
        return OpenAI(base_url="https://api.groq.com/openai/v1", api_key=api_key)
    else:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            sys.exit("ERROR: Set OPENAI_API_KEY environment variable.\n"
                     "  Get a key at https://platform.openai.com/api-keys")
        return OpenAI(api_key=api_key)


# ---------------------------------------------------------------------------
# STEP 2: Define your two prompt versions
# ---------------------------------------------------------------------------
# v1 = your current detailed prompt (the baseline)
# v2 = the new shorter prompt you want to test

PROMPTS = {
    "v1": (
        "You are a helpful customer support agent for Acme Corp.\n"
        "Always greet the customer warmly. Be polite, thorough, and specific.\n"
        "When discussing refunds, mention the 30-day policy.\n"
        "When discussing passwords, provide the reset link: acme.com/reset.\n"
        "When discussing billing, offer to check their account.\n"
        "If the issue is complex, offer to escalate to a specialist.\n"
        "Always ask if there's anything else you can help with.\n"
        "Sign off with: 'Best regards, Acme Support Team'"
    ),
    "v2": (
        "You are Acme Corp support. Be helpful, concise, and accurate."
    ),
}


# ---------------------------------------------------------------------------
# STEP 3: Your app function — runs the chatbot
# ---------------------------------------------------------------------------

def run_app(question: str, version: str, client, model: str) -> str:
    """Call your chatbot with a question under a specific prompt version."""
    response = client.chat.completions.create(
        model=model,
        temperature=0.3,      # low temp for consistency
        max_tokens=200,
        messages=[
            {"role": "system", "content": PROMPTS[version]},
            {"role": "user", "content": question},
        ],
    )
    return response.choices[0].message.content


# ---------------------------------------------------------------------------
# STEP 4: Your judge — scores each answer 0.0 to 1.0
# ---------------------------------------------------------------------------
# LLMJudge sends a grading prompt to a cheap LLM and parses the score.
# You need an API key for this — it can be the SAME key as your app,
# or a different provider entirely (e.g. app=OpenAI, judge=Groq).

def make_judge(client, model: str):
    """Create an LLM-as-judge using the same client."""
    return LLMJudge.from_openai(client, model=model)


# ---------------------------------------------------------------------------
# STEP 5: Test questions — real questions your users ask
# ---------------------------------------------------------------------------
# 30+ questions for a confident SHIP verdict.
# Below 30, the gate can only catch catastrophes (REGRESSION), never SHIP.

QUESTIONS = [
    # Billing & refunds
    {"question": "How do I get a refund?", "reference": None},
    {"question": "I was charged twice this month, what should I do?", "reference": None},
    {"question": "Can I get a partial refund if I cancel mid-month?", "reference": None},
    {"question": "Where do I find my invoice?", "reference": None},
    {"question": "How do I update my credit card?", "reference": None},
    {"question": "Why was my payment declined?", "reference": None},

    # Account management
    {"question": "How do I reset my password?", "reference": None},
    {"question": "How do I change my email address?", "reference": None},
    {"question": "How do I cancel my account?", "reference": None},
    {"question": "Can I have two accounts with the same email?", "reference": None},
    {"question": "How do I enable two-factor authentication?", "reference": None},

    # Product questions
    {"question": "What are your support hours?", "reference": None},
    {"question": "Do you offer a student discount?", "reference": None},
    {"question": "What's the difference between the free and pro plans?", "reference": None},
    {"question": "Can I upgrade my plan mid-cycle?", "reference": None},
    {"question": "Is there an API I can use?", "reference": None},

    # Issues & troubleshooting
    {"question": "My order hasn't arrived yet, it's been 2 weeks", "reference": None},
    {"question": "The app keeps crashing when I open it", "reference": None},
    {"question": "I can't log in even though my password is correct", "reference": None},
    {"question": "My data seems to have disappeared after the update", "reference": None},
    {"question": "The export feature isn't working", "reference": None},

    # General
    {"question": "Can I talk to a human agent?", "reference": None},
    {"question": "Do you have a mobile app?", "reference": None},
    {"question": "How do I integrate with Slack?", "reference": None},
    {"question": "What's your privacy policy?", "reference": None},
    {"question": "Can I transfer my subscription to someone else?", "reference": None},
    {"question": "How do I delete my data?", "reference": None},
    {"question": "What payment methods do you accept?", "reference": None},
    {"question": "Is my data encrypted?", "reference": None},
    {"question": "How do I contact you by phone?", "reference": None},
]


# ---------------------------------------------------------------------------
# STEP 6: Gold set — hand-labeled examples to calibrate the judge
# ---------------------------------------------------------------------------
# YOU must rate these answers yourself. Do NOT use the LLM to generate these
# scores — that makes calibration circular and the library WILL warn you.
#
# How to build this:
#   1. Run your bot on ~20 questions
#   2. Read each answer yourself
#   3. Give it an honest 0.0-1.0 score
#   4. Put it here

GOLD = [
    {"input": "How do I get a refund?",
     "response": "To request a refund, go to your Account Settings > Orders > "
                 "select the order > click 'Request Refund'. Our policy covers "
                 "refunds within 30 days of purchase. Refunds are processed in "
                 "5-7 business days. Is there anything else I can help with?",
     "human": 0.95},

    {"input": "How do I get a refund?",
     "response": "Contact support.",
     "human": 0.15},

    {"input": "How do I reset my password?",
     "response": "You can reset your password at acme.com/reset. Enter your "
                 "email and we'll send you a reset link within a few minutes. "
                 "Check your spam folder if you don't see it.",
     "human": 0.90},

    {"input": "How do I reset my password?",
     "response": "I don't know how to help with that.",
     "human": 0.0},

    {"input": "What are your support hours?",
     "response": "We're available 24/7 via live chat. Phone support is "
                 "available Monday-Friday 9am-5pm Pacific Time.",
     "human": 0.92},

    {"input": "I was charged twice",
     "response": "I'm sorry about that! I can see the duplicate charge on your "
                 "account. I've initiated a refund for $29.99 which will appear "
                 "in 3-5 business days. Is there anything else?",
     "human": 0.97},

    {"input": "I was charged twice",
     "response": "Check your bank statement.",
     "human": 0.10},

    {"input": "Can I cancel my account?",
     "response": "Yes, you can cancel anytime from Settings > Subscription > "
                 "Cancel. Your access continues until the end of your billing "
                 "period. We'd love to know why you're leaving — any feedback "
                 "helps us improve!",
     "human": 0.93},

    {"input": "Do you offer a student discount?",
     "response": "Yes! Students get 50% off with a valid .edu email. Apply at "
                 "acme.com/students with your student email.",
     "human": 0.88},

    {"input": "Do you offer a student discount?",
     "response": "Maybe. Check the website.",
     "human": 0.15},

    {"input": "My order hasn't arrived",
     "response": "I'm sorry your order is delayed. Let me look into this — "
                 "could you share your order number? In the meantime, you can "
                 "track your shipment at acme.com/track.",
     "human": 0.85},

    {"input": "The app keeps crashing",
     "response": "Sorry about that! Try these steps: 1) Update to the latest "
                 "version. 2) Clear the app cache. 3) Restart your device. If "
                 "it still crashes, email crash-reports@acme.com with your "
                 "device model and OS version.",
     "human": 0.91},

    {"input": "The app keeps crashing",
     "response": "Try restarting.",
     "human": 0.25},

    {"input": "Can I upgrade my plan?",
     "response": "Absolutely! Go to Settings > Subscription > Change Plan. "
                 "You'll only be charged the prorated difference for the "
                 "remaining days in your cycle.",
     "human": 0.90},

    {"input": "Is my data encrypted?",
     "response": "Yes, all data is encrypted at rest (AES-256) and in transit "
                 "(TLS 1.3). We also support end-to-end encryption for "
                 "sensitive documents on Pro plans.",
     "human": 0.94},

    {"input": "Is my data encrypted?",
     "response": "Yes.",
     "human": 0.30},

    {"input": "How do I contact you by phone?",
     "response": "Our phone line is 1-800-ACME-HLP, available Mon-Fri 9am-5pm "
                 "PT. For faster help, try our 24/7 live chat!",
     "human": 0.88},

    {"input": "What payment methods do you accept?",
     "response": "We accept Visa, Mastercard, American Express, PayPal, and "
                 "bank transfers. For enterprise plans, we also support "
                 "invoicing with NET-30 terms.",
     "human": 0.92},

    {"input": "How do I delete my data?",
     "response": "Go to Settings > Privacy > Request Data Deletion. This is "
                 "permanent and takes up to 30 days to process. You'll receive "
                 "a confirmation email when complete.",
     "human": 0.90},

    {"input": "Can I talk to a human?",
     "response": "Of course! Click the 'Talk to Agent' button in the bottom "
                 "right corner of any page, or call us at 1-800-ACME-HLP "
                 "during business hours.",
     "human": 0.87},
]


# ---------------------------------------------------------------------------
# STEP 7: Run everything
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Evaluate chatbot prompt change")
    parser.add_argument("--provider", default="openai", choices=["openai", "groq"],
                        help="LLM provider (default: openai)")
    parser.add_argument("--app-model", default=None,
                        help="Model for the chatbot (default: gpt-4o-mini / llama-3.3-70b)")
    parser.add_argument("--judge-model", default=None,
                        help="Model for the judge (default: same as app-model)")
    args = parser.parse_args()

    # Defaults per provider
    if args.provider == "groq":
        app_model = args.app_model or "llama-3.3-70b-versatile"
        judge_model = args.judge_model or "llama-3.3-70b-versatile"
    else:
        app_model = args.app_model or "gpt-4o-mini"
        judge_model = args.judge_model or "gpt-4o-mini"

    print(f"Provider: {args.provider}")
    print(f"App model: {app_model}")
    print(f"Judge model: {judge_model}")
    print(f"Questions: {len(QUESTIONS)}")
    print(f"Gold labels: {len(GOLD)}")
    print("=" * 60)

    # Set up client and judge
    client = get_client(args.provider)
    judge_fn = make_judge(client, judge_model)

    def score(question, answer, reference=None):
        return judge_fn(question, answer)

    # Run eval: each question × each version
    records = []
    for i, item in enumerate(QUESTIONS):
        q = item["question"]
        print(f"\n[{i+1}/{len(QUESTIONS)}] {q}")
        for ver in ("v1", "v2"):
            ans = run_app(q, ver, client, app_model)
            s = score(q, ans)
            records.append({"input": q, "version": ver, "score": s})
            print(f"  {ver}: score={s:.2f} | {ans[:80]}...")

    # Save raw scores
    with open("evals.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["input", "version", "score"])
        w.writeheader()
        w.writerows(records)
    print(f"\nSaved scores to evals.csv")

    # Calibrate judge against gold set
    print("\n" + "=" * 60)
    print("JUDGE CALIBRATION")
    print("=" * 60)
    cal = Judge(score).calibrate(GOLD)
    print(f"  kappa:    {cal['kappa']:.3f}   (agreement with human labels)")
    print(f"  error_sd: {cal['error_sd']:.3f}   (judge noise, propagated into CI)")
    print(f"  n_gold:   {cal['n_gold']}")
    if cal.get("warning"):
        print(f"  WARNING:  {cal['warning']}")

    # Run the gate
    print("\n" + "=" * 60)
    print("GATE DECISION")
    print("=" * 60)
    sa, sb, cids, meta = assemble_records(records, "v1", "v2")
    dec = gate(sa, sb, cids, judge_error_sd=cal["error_sd"], kappa=cal["kappa"])

    print(f"\n  VERDICT:  {dec.verdict}")
    print(f"  95% CI:   ({dec.delta_ci[0]:.3f}, {dec.delta_ci[1]:.3f})")
    print(f"  Note:     {dec.note}")

    if dec.flagged_clusters:
        print(f"  Flagged:  clusters {dec.flagged_clusters}")

    # Explain what the verdict means
    print("\n" + "-" * 60)
    explanations = {
        "SHIP": "v2 is not worse than v1. Safe to deploy the shorter prompt!",
        "HOLD": "Not enough evidence. Add more test questions and re-run.",
        "REGRESSION": "v2 is significantly worse than v1. Keep the current prompt.",
        "SHIP_WITH_FLAGS": "Overall fine, but check the flagged clusters above.",
        "JUDGE_INADMISSIBLE": "Your judge disagrees with humans too much. Fix your gold set.",
    }
    print(f"  → {explanations.get(dec.verdict, dec.verdict)}")
    print("-" * 60)


if __name__ == "__main__":
    main()
