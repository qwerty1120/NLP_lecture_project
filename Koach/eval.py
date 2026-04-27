import os
import re
import json
import csv
import time
import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests


BASE_URL = "https://factchat-cloud.mindlogic.ai/v1/api"
API_KEY_ENV = "FACTCHAT_API_KEY"


class FactChatClient:
    def __init__(self, api_key: Optional[str] = None, timeout: int = 120):
        self.api_key = api_key or os.getenv(API_KEY_ENV)
        if not self.api_key:
            raise ValueError(
                f"API key not found. Please set the {API_KEY_ENV} environment variable."
            )
        self.timeout = timeout

    def _post(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        url = f"{BASE_URL}/{path}"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        response = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=self.timeout,
        )

        try:
            response.raise_for_status()
        except requests.HTTPError as e:
            raise RuntimeError(
                f"HTTP error: {response.status_code}\n"
                f"URL: {url}\n"
                f"Response: {response.text}"
            ) from e

        try:
            return response.json()
        except json.JSONDecodeError as e:
            raise RuntimeError(f"Failed to parse JSON response:\n{response.text}") from e

    def anthropic_messages(
        self,
        model: str,
        user_text: str,
        max_tokens: int = 2048,
        system_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": user_text}],
        }
        if system_prompt:
            payload["system"] = system_prompt
        return self._post("anthropic/messages", payload)

    def openai_chat_completions(
        self,
        model: str,
        user_text: str,
        max_tokens: int = 2048,
        system_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_text})

        payload = {
            "model": model,
            "messages": messages,
        }
        return self._post("openai/chat/completions", payload)


def extract_anthropic_text(response_json: Dict[str, Any]) -> str:
    content = response_json.get("content", [])
    texts = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text":
            texts.append(block.get("text", ""))
    return "\n".join(t for t in texts if t).strip()


def extract_openai_text(response_json: Dict[str, Any]) -> str:
    choices = response_json.get("choices", [])
    if not choices:
        return ""
    message = choices[0].get("message", {})
    return str(message.get("content", "")).strip()


def extract_model_text(provider: str, response_json: Dict[str, Any]) -> str:
    if provider == "anthropic":
        return extract_anthropic_text(response_json)
    return extract_openai_text(response_json)


def find_output_files(target_path: Path) -> List[Path]:
    if target_path.is_file():
        if target_path.name.endswith("_output.txt"):
            return [target_path]
        raise ValueError(f"Expected a *_output.txt file, got: {target_path}")

    if target_path.is_dir():
        files = sorted([p for p in target_path.rglob("*_output.txt") if p.is_file()])
        if not files:
            raise ValueError(f"No *_output.txt files found in: {target_path}")
        return files

    raise FileNotFoundError(f"Target path not found: {target_path}")


def infer_prompt_file(
    output_file: Path,
    result_root: Path,
    prompt_root: Path,
    prompt_extensions: List[str],
) -> Optional[Path]:
    rel = output_file.relative_to(result_root)
    stem = output_file.stem  # e.g. q1_output
    if not stem.endswith("_output"):
        return None

    prompt_stem = stem[:-7]  # remove "_output"
    candidate_base = (prompt_root / rel.parent / prompt_stem)

    for ext in prompt_extensions:
        candidate = candidate_base.with_suffix(ext)
        if candidate.exists():
            return candidate

    return None


def read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def parse_labeled_sections(text: str) -> Dict[str, str]:
    """
    Parse sections like:
    Question:
    ...
    Answer:
    ...
    Pronunciation:
    ...
    Feedback:
    ...
    """
    labels = ["Question", "Answer", "Pronunciation", "Feedback"]
    pattern = re.compile(
        r"(?P<label>Question|Answer|Pronunciation|Feedback)\s*:\s*",
        re.IGNORECASE
    )

    matches = list(pattern.finditer(text))
    sections: Dict[str, str] = {}

    if not matches:
        return sections

    for i, match in enumerate(matches):
        label = match.group("label").capitalize()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        content = text[start:end].strip()
        sections[label] = content

    return sections


def automatic_eval(output_text: str) -> Dict[str, Any]:
    sections = parse_labeled_sections(output_text)

    required_labels = ["Question", "Answer", "Pronunciation", "Feedback"]
    present_labels = [label for label in required_labels if label in sections]
    missing_labels = [label for label in required_labels if label not in sections]

    metrics = {
        "format_has_labels": len(present_labels) > 0,
        "field_completion_rate": len(present_labels) / len(required_labels),
        "missing_fields": missing_labels,
        "num_chars": len(output_text),
        "num_lines": len(output_text.splitlines()),
        "question_chars": len(sections.get("Question", "")),
        "answer_chars": len(sections.get("Answer", "")),
        "pronunciation_chars": len(sections.get("Pronunciation", "")),
        "feedback_chars": len(sections.get("Feedback", "")),
        "sections": sections,
    }
    return metrics


def build_judge_prompt(
    source_prompt: Optional[str],
    generated_output: str,
) -> str:
    source_prompt_block = source_prompt if source_prompt else "(source prompt not found)"

    return f"""
You are an evaluator for a Korean interview practice assistant for Japanese students.

The system is supposed to generate:
- one likely Korean university interview question
- one model answer in Korean
- one Japanese-script pronunciation guide for the Korean answer
- one short feedback for speaking practice

Below is the original generation prompt used by the system:
---
{source_prompt_block}
---

Below is the generated output to evaluate:
---
{generated_output}
---

Evaluate the generated output on the following criteria using a 1-5 scale:
1. question_relevance
2. answer_naturalness
3. politeness_fit
4. pronunciation_readability
5. feedback_helpfulness
6. format_quality
7. overall_usefulness

Also assign zero or more failure tags from this list:
- missing_field
- unnatural_answer
- too_formal
- too_casual
- hard_to_read_pronunciation
- vague_feedback
- question_answer_mismatch
- overly_long
- poor_format

Return JSON only in the following format:
{{
  "scores": {{
    "question_relevance": 0,
    "answer_naturalness": 0,
    "politeness_fit": 0,
    "pronunciation_readability": 0,
    "feedback_helpfulness": 0,
    "format_quality": 0,
    "overall_usefulness": 0
  }},
  "failure_tags": [],
  "summary": ""
}}
""".strip()


def extract_json_block(text: str) -> Dict[str, Any]:
    text = text.strip()

    # First try direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Fallback: extract first {...} block
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("Could not find JSON object in judge output.")

    json_block = match.group(0)
    return json.loads(json_block)


def llm_judge_eval(
    client: FactChatClient,
    provider: str,
    model: str,
    source_prompt: Optional[str],
    generated_output: str,
    max_tokens: int = 2048,
    system_prompt: Optional[str] = None,
) -> Dict[str, Any]:
    judge_prompt = build_judge_prompt(
        source_prompt=source_prompt,
        generated_output=generated_output,
    )

    if provider == "anthropic":
        response_json = client.anthropic_messages(
            model=model,
            user_text=judge_prompt,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
        )
    else:
        response_json = client.openai_chat_completions(
            model=model,
            user_text=judge_prompt,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
        )

    raw_text = extract_model_text(provider, response_json)
    parsed = extract_json_block(raw_text)

    return {
        "judge_raw_response": response_json,
        "judge_text": raw_text,
        "judge_parsed": parsed,
    }


def save_eval_file(
    eval_root: Path,
    result_root: Path,
    output_file: Path,
    eval_data: Dict[str, Any],
) -> Path:
    rel = output_file.relative_to(result_root)
    out_dir = eval_root / rel.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_name = output_file.name.replace("_output.txt", "_eval.json")
    eval_path = out_dir / eval_name

    eval_path.write_text(
        json.dumps(eval_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return eval_path


def flatten_summary_row(
    rel_path: str,
    auto_eval: Dict[str, Any],
    judge_eval: Optional[Dict[str, Any]],
    elapsed_sec: float,
) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "file": rel_path,
        "elapsed_sec": round(elapsed_sec, 4),
        "format_has_labels": auto_eval["format_has_labels"],
        "field_completion_rate": auto_eval["field_completion_rate"],
        "num_chars": auto_eval["num_chars"],
        "num_lines": auto_eval["num_lines"],
        "question_chars": auto_eval["question_chars"],
        "answer_chars": auto_eval["answer_chars"],
        "pronunciation_chars": auto_eval["pronunciation_chars"],
        "feedback_chars": auto_eval["feedback_chars"],
        "missing_fields": "|".join(auto_eval["missing_fields"]),
    }

    if judge_eval is not None:
        parsed = judge_eval["judge_parsed"]
        scores = parsed.get("scores", {})
        failure_tags = parsed.get("failure_tags", [])
        row.update({
            "question_relevance": scores.get("question_relevance"),
            "answer_naturalness": scores.get("answer_naturalness"),
            "politeness_fit": scores.get("politeness_fit"),
            "pronunciation_readability": scores.get("pronunciation_readability"),
            "feedback_helpfulness": scores.get("feedback_helpfulness"),
            "format_quality": scores.get("format_quality"),
            "overall_usefulness": scores.get("overall_usefulness"),
            "failure_tags": "|".join(failure_tags),
            "judge_summary": parsed.get("summary", ""),
        })
    else:
        row.update({
            "question_relevance": None,
            "answer_naturalness": None,
            "politeness_fit": None,
            "pronunciation_readability": None,
            "feedback_helpfulness": None,
            "format_quality": None,
            "overall_usefulness": None,
            "failure_tags": "",
            "judge_summary": "",
        })

    return row


def save_summary_csv(summary_path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())

    with summary_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def compute_aggregate(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {}

    def mean_of(key: str) -> Optional[float]:
        vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
        if not vals:
            return None
        return round(sum(vals) / len(vals), 4)

    aggregate = {
        "num_files": len(rows),
        "mean_field_completion_rate": mean_of("field_completion_rate"),
        "mean_elapsed_sec": mean_of("elapsed_sec"),
        "mean_question_relevance": mean_of("question_relevance"),
        "mean_answer_naturalness": mean_of("answer_naturalness"),
        "mean_politeness_fit": mean_of("politeness_fit"),
        "mean_pronunciation_readability": mean_of("pronunciation_readability"),
        "mean_feedback_helpfulness": mean_of("feedback_helpfulness"),
        "mean_format_quality": mean_of("format_quality"),
        "mean_overall_usefulness": mean_of("overall_usefulness"),
    }

    tag_counts: Dict[str, int] = {}
    for row in rows:
        tags = row.get("failure_tags", "")
        if not tags:
            continue
        for tag in tags.split("|"):
            if tag:
                tag_counts[tag] = tag_counts.get(tag, 0) + 1

    aggregate["failure_tag_counts"] = tag_counts
    return aggregate


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate generated outputs under result/ and save mirrored eval files under eval/."
    )
    parser.add_argument(
        "--provider",
        choices=["anthropic", "openai"],
        default="openai",
        help="Judge API provider.",
    )
    parser.add_argument(
        "--model",
        default="gpt-5",
        help="Judge model name.",
    )
    parser.add_argument(
        "--target",
        required=True,
        help="Relative path under result/, e.g. 'component' or 'component/file_output.txt'. Absolute paths also work.",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=2048,
        help="Judge max tokens.",
    )
    parser.add_argument(
        "--system",
        default="You are a strict but fair evaluator. Return valid JSON only.",
        help="Optional system prompt for judge model.",
    )
    parser.add_argument(
        "--skip_judge",
        action="store_true",
        help="Run only automatic evaluation without calling the judge model.",
    )
    parser.add_argument(
        "--prompt_extensions",
        nargs="+",
        default=[".txt", ".md"],
        help="Possible prompt file extensions.",
    )
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    prompt_root = base_dir / "prompt"
    result_root = base_dir / "result"
    eval_root = base_dir / "eval"

    target_path = Path(args.target)
    if not target_path.is_absolute():
        target_path = result_root / target_path

    output_files = find_output_files(target_path)
    client = None if args.skip_judge else FactChatClient()

    print(f"Prompt root : {prompt_root}")
    print(f"Result root : {result_root}")
    print(f"Eval root   : {eval_root}")
    print(f"Files to eval: {len(output_files)}\n")

    summary_rows: List[Dict[str, Any]] = []

    for i, output_file in enumerate(output_files, start=1):
        print(f"[{i}/{len(output_files)}] {output_file}")

        generated_output = read_text_file(output_file)
        auto_eval = automatic_eval(generated_output)

        prompt_file = infer_prompt_file(
            output_file=output_file,
            result_root=result_root,
            prompt_root=prompt_root,
            prompt_extensions=args.prompt_extensions,
        )
        source_prompt = read_text_file(prompt_file) if prompt_file and prompt_file.exists() else None

        judge_eval = None
        start_time = time.time()

        if not args.skip_judge:
            try:
                judge_eval = llm_judge_eval(
                    client=client,
                    provider=args.provider,
                    model=args.model,
                    source_prompt=source_prompt,
                    generated_output=generated_output,
                    max_tokens=args.max_tokens,
                    system_prompt=args.system,
                )
            except Exception as e:
                judge_eval = {
                    "judge_raw_response": None,
                    "judge_text": "",
                    "judge_parsed": {
                        "scores": {},
                        "failure_tags": ["judge_error"],
                        "summary": f"Judge evaluation failed: {str(e)}"
                    }
                }

        elapsed_sec = time.time() - start_time

        eval_data = {
            "output_file": str(output_file),
            "prompt_file": str(prompt_file) if prompt_file else None,
            "automatic_eval": auto_eval,
            "judge_eval": judge_eval,
            "elapsed_sec": round(elapsed_sec, 4),
        }

        eval_path = save_eval_file(
            eval_root=eval_root,
            result_root=result_root,
            output_file=output_file,
            eval_data=eval_data,
        )

        rel_path = str(output_file.relative_to(result_root))
        row = flatten_summary_row(
            rel_path=rel_path,
            auto_eval=auto_eval,
            judge_eval=judge_eval,
            elapsed_sec=elapsed_sec,
        )
        summary_rows.append(row)

        print(f"Saved eval: {eval_path}")
        if judge_eval is not None:
            print(f"Overall usefulness: {judge_eval['judge_parsed'].get('scores', {}).get('overall_usefulness')}")
        print()

    # Save summary for the requested subtree
    if target_path.is_dir():
        rel_target = target_path.relative_to(result_root)
        summary_dir = eval_root / rel_target
    else:
        rel_target = target_path.parent.relative_to(result_root)
        summary_dir = eval_root / rel_target

    summary_csv_path = summary_dir / "summary.csv"
    summary_json_path = summary_dir / "summary.json"

    save_summary_csv(summary_csv_path, summary_rows)

    aggregate = compute_aggregate(summary_rows)
    summary_json_path.write_text(
        json.dumps(aggregate, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("Done.")
    print(f"Summary CSV : {summary_csv_path}")
    print(f"Summary JSON: {summary_json_path}")


if __name__ == "__main__":
    main()