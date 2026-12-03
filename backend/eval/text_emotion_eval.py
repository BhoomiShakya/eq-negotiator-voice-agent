"""How well does each reader recognise the emotion in a typed message?

    cd backend && PYTHONPATH=. .venv/bin/python eval/text_emotion_eval.py

Compares the local text model (TEXT_EMOTION_MODEL) with the Claude reader the app uses (needs the
claude CLI logged in, or an API key). Prints three scores per reader:

  strict   the label equals my label
  lenient  ... or one of the alternatives I marked as genuinely ambiguous
  valence  negative (sadness, anger, fear, disgust) vs not, which is what switches on tough mode

CAVEATS: 40 messages is a small set, and I wrote the labels myself (in the style of a debt-helpline
caller, plus the paper's Figure 3 lines and four messages typed into the app that the local model got
wrong), so a reader that shares my judgement is favoured. Treat it as a regression check and a rough
guide, not a benchmark. Result when this was added: local DistilRoBERTa 78% strict / 95% valence
(deterministic); Claude Haiku about 95% strict (92-98% over five runs, the model is not perfectly
repeatable) and 100% valence every run; Claude Sonnet 92% / 100% in one run.
"""
import asyncio
import sys
import time

from app.agent import build_agent, build_emotion_classifier
from app.config import settings
from app.emotions import NEGATIVE, from_llm_label
from app.recognition import TextEmotionAnalyzer

# (text, my label, other acceptable labels)
DATA = [
 # neutral
 ("i how are you?", "neutral", []),                                        # user
 ("What documents do I need to send you?", "neutral", []),
 ("Can you tell me my current balance?", "neutral", []),
 ("I'd like to change my payment date to the 15th.", "neutral", []),
 ("Hello, I'm calling about my account.", "neutral", []),
 ("What time do you close today?", "neutral", []),
 ("Okay, and how long does the process usually take?", "neutral", []),
 # joy
 ("you know what i bought new car yesterday and its yellow in colour", "joy", ["neutral"]),   # user
 ("Great news, I just got my tax refund and I can pay off the whole balance!", "joy", []),
 ("Thank you so much, that's exactly what I needed!", "joy", []),
 ("New chapter unlocked! What are the best habits to keep my finance stability after this fresh start?", "joy", []),
 ("I finally got the job! I start on Monday.", "joy", []),
 ("I'm so relieved, the payment went through.", "joy", []),
 # sadness
 ("I'm drowning in debt. Is settlement even worth it, or should I just give up and file for bankruptcy?", "sadness", []),
 ("I feel like I'm failing my family.", "sadness", []),
 ("It seems hopeless. I agreed to settle, but now I can't even manage the payments. Where do I turn?", "sadness", []),
 ("I lost my job last month and I honestly don't know what to do anymore.", "sadness", ["fear"]),
 ("I'm so ashamed that it got this bad.", "sadness", []),
 # anger
 ("Your company is completely useless. Nobody knows how to handle my account.", "anger", []),   # user
 ("I've explained this repeatedly. Why can't you understand something so simple?", "anger", []),  # user
 ("What kind of ridiculous fees are they hiding in these debt settlement deals? I'm sick of getting ripped off!", "anger", []),
 ("This is the third time you've charged me twice. Fix it now!", "anger", []),
 ("Stop calling me at work, it's harassment!", "anger", []),
 ("I'm furious that nobody called me back like you promised.", "anger", []),
 ("Those guys sent my debt to collections. Can I still settle this, or am I completely screwed now?", "anger", ["fear"]),
 # fear
 ("What if settling my debts means I can't get grants anymore? I don't know how I'd survive without them.", "fear", []),
 ("I'm scared they're going to take my house.", "fear", []),
 ("Am I going to be sued? I'm really worried about this.", "fear", []),
 ("What happens if I can't make the payment on Friday? I'm panicking.", "fear", []),
 ("I'm afraid my credit score will be destroyed forever.", "fear", []),
 # surprise
 ("Wait, what? You're telling me the debt was already paid off?", "surprise", []),
 ("Hold on, you mean this isn't the end? My credit can bounce back better? How soon can I begin?", "surprise", ["joy"]),
 ("Wow, I didn't expect the fee to be waived!", "surprise", ["joy"]),
 ("Seriously? You can really cut it by half?", "surprise", []),
 ("I can't believe it, that's a lot less than I thought!", "surprise", ["joy"]),
 # disgust
 ("After getting robbed by hospitals, I now have to bargain with medical debts too? How completely broken this country is.", "disgust", ["anger"]),
 ("That's disgusting, charging a widow late fees right after the funeral.", "disgust", ["anger"]),
 ("It's revolting how collectors treat people who are already struggling.", "disgust", ["anger"]),
 ("These predatory lenders make me sick.", "disgust", ["anger"]),
 ("What a shameful way to run a business.", "disgust", ["anger"]),
]


PARALLEL = 6


def score(name, preds, seconds=None):
    n = len(DATA)
    strict = lenient = valence = 0
    misses = []
    for (text, want, alternatives), got in zip(DATA, preds):
        strict += got == want
        ok = got == want or got in alternatives
        lenient += ok
        valence += (got in NEGATIVE) == (want in NEGATIVE)
        if not ok:
            misses.append((want, got, text))
    speed = f"{sum(seconds) / len(seconds):.1f}s/msg" if seconds else "~10ms/msg"
    print(f"{name:34s} strict {strict:2d}/{n} ({strict / n:4.0%})  lenient {lenient:2d}/{n} ({lenient / n:4.0%})  valence {valence:2d}/{n} ({valence / n:4.0%})  {speed}")
    for want, got, text in misses:
        print(f"      want {want:8s} got {got:8s} | {text[:80]}")


async def read_with_claude(classifier):
    gate = asyncio.Semaphore(PARALLEL)

    async def one(text):
        async with gate:
            started = time.perf_counter()
            try:
                label = from_llm_label(await classifier.classify_emotion(text)).label
            except Exception as exc:  # report it as a miss instead of stopping the run
                label = f"ERR:{type(exc).__name__}"
            return label, time.perf_counter() - started

    return await asyncio.gather(*(one(text) for text, _, _ in DATA))


async def main():
    local = TextEmotionAnalyzer(settings)
    local.warmup()
    if not local.state.ready:
        sys.exit(f"local model did not load: {local.state.error}")
    score(f"local ({settings.text_emotion_model.split('/')[-1][:24]})", [local.classify(t).label for t, _, _ in DATA])

    classifier = build_emotion_classifier(settings, build_agent(settings))
    if classifier is None:
        print("no Claude connection configured (see LLM_PROVIDER); skipping the Claude reader")
        return
    results = await read_with_claude(classifier)
    score(f"Claude ({settings.text_emotion_llm_model})", [r[0] for r in results], [r[1] for r in results])


if __name__ == "__main__":
    asyncio.run(main())
