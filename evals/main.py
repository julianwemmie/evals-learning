
import json
import re
from dotenv import load_dotenv
import anthropic
import openai

load_dotenv()

OLLAMA = openai.OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
CLAUDE = anthropic.Anthropic()

MODEL_A = "llama3.2:3b"
MODEL_B = "qwen3:1.7b"

TEST_PROMPTS = [
    {"id": "hash_table", "prompt": "What is a hash table? Explain simply.", "category": "cs"},
    {"id": "photosynthesis", "prompt": "How does photosynthesis work?", "category": "science"},
    {"id": "pasta", "prompt": "How do I make good pasta?", "category": "everyday"},
    {"id": "recursion", "prompt": "Explain recursion with an example.", "category": "cs"},
    {"id": "sleep", "prompt": "Why do humans need sleep?", "category": "science"},
    {"id": "git", "prompt": "Explain git branching to a beginner.", "category": "cs"},
    {"id": "rain", "prompt": "Why does it rain?", "category": "science"},
    {"id": "interview", "prompt": "How should I prepare for a job interview?", "category": "advice"},
    {"id": "regex", "prompt": "What are regular expressions and when should I use them?", "category": "cs"},
    {"id": "bread", "prompt": "How does yeast make bread rise?", "category": "science"},
]

JUDGE_PROMPT = """Score this AI response on three dimensions (1-5 each):

1. **Accuracy**: Is the information factually correct?
2. **Clarity**: Is the explanation clear and easy to follow?
3. **Completeness**: Does it adequately address the question?

Prompt: {prompt}
Response: {response}

Reply in JSON: {{"accuracy": <1-5>, "clarity": <1-5>, "completeness": <1-5>, "overall": <1-5>}}"""


def get_response(model: str, prompt: str) -> str:
    """Get a response from an Ollama model."""
    r = OLLAMA.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=512,
    )
    return r.choices[0].message.content


def judge(prompt: str, response: str) -> dict:
    """Use Claude to score a response."""
    msg = CLAUDE.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=256,
        messages=[{"role": "user", "content": JUDGE_PROMPT.format(prompt=prompt, response=response)}],
    )
    text = msg.content[0].text
    match = re.search(r'\{[^}]+\}', text)
    if match:
        return json.loads(match.group())
    return {"accuracy": 0, "clarity": 0, "completeness": 0, "overall": 0}


print(f"Evaluating {MODEL_A} vs {MODEL_B} on {len(TEST_PROMPTS)} prompts...\n")

scores_a = []
scores_b = []

for tc in TEST_PROMPTS:
    print(f"  {tc['id']}...", end=" ", flush=True)

    resp_a = get_response(MODEL_A, tc["prompt"])
    resp_b = get_response(MODEL_B, tc["prompt"])

    judge_a = judge(tc["prompt"], resp_a)
    judge_b = judge(tc["prompt"], resp_b)

    scores_a.append(judge_a)
    scores_b.append(judge_b)

    print(f"{MODEL_A}: {judge_a.get('overall', '?')}/5  |  {MODEL_B}: {judge_b.get('overall', '?')}/5")

def avg(scores, key):
    vals = [s.get(key, 0) for s in scores if isinstance(s.get(key), (int, float))]
    return sum(vals) / len(vals) if vals else 0

print(f"\n{'='*60}")
print(f"  RESULTS: {MODEL_A} vs {MODEL_B}")
print(f"{'='*60}")
print(f"  {'Dimension':<20} {MODEL_A:<15} {MODEL_B:<15}")
print(f"  {'-'*50}")
for dim in ["accuracy", "clarity", "completeness", "overall"]:
    a = avg(scores_a, dim)
    b = avg(scores_b, dim)
    winner = "<" if a < b else ">" if a > b else "="
    print(f"  {dim:<20} {a:<15.2f} {b:<15.2f} {winner}")