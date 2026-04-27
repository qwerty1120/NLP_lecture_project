import os
import json
import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests


BASE_URL = "https://factchat-cloud.mindlogic.ai/v1/api"
API_KEY_ENV = "FACTCHAT_API_KEY"


class FactChatClient:
    def __init__(self, api_key: Optional[str] = None, timeout: int = 60):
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
        max_tokens: int = 1024,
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


def read_prompt_file(prompt_file: Path) -> str:
    return prompt_file.read_text(encoding="utf-8").strip()


def find_prompt_files(target_path: Path, allowed_suffixes: set[str]) -> List[Path]:
    if target_path.is_file():
        if target_path.suffix.lower() in allowed_suffixes:
            return [target_path]
        raise ValueError(f"Unsupported file extension: {target_path}")

    if target_path.is_dir():
        files = [
            p for p in target_path.rglob("*")
            if p.is_file() and p.suffix.lower() in allowed_suffixes
        ]
        if not files:
            raise ValueError(f"No prompt files found in: {target_path}")
        return sorted(files)

    raise FileNotFoundError(f"Prompt path not found: {target_path}")


def save_result(
    result_root: Path,
    prompt_root: Path,
    prompt_file: Path,
    response_json: Dict[str, Any],
    extracted_text: str,
) -> None:
    relative_path = prompt_file.relative_to(prompt_root)
    output_dir = result_root / relative_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    stem = prompt_file.stem

    response_path = output_dir / f"{stem}_response.json"
    text_path = output_dir / f"{stem}_output.txt"

    response_path.write_text(
        json.dumps(response_json, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    text_path.write_text(extracted_text, encoding="utf-8")


def run_one_prompt(
    client: FactChatClient,
    provider: str,
    model: str,
    prompt_text: str,
    max_tokens: int,
    system_prompt: Optional[str],
) -> tuple[Dict[str, Any], str]:
    if provider == "anthropic":
        response_json = client.anthropic_messages(
            model=model,
            user_text=prompt_text,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
        )
        extracted_text = extract_anthropic_text(response_json)
    else:
        response_json = client.openai_chat_completions(
            model=model,
            user_text=prompt_text,
            system_prompt=system_prompt,
        )
        extracted_text = extract_openai_text(response_json)

    return response_json, extracted_text


def main():
    parser = argparse.ArgumentParser(
        description="Run prompts from prompt/ and save mirrored outputs under result/."
    )
    parser.add_argument(
        "--provider",
        choices=["anthropic", "openai"],
        default="anthropic",
        help="Which API endpoint to call.",
    )
    parser.add_argument(
        "--model",
        default="claude-sonnet-4-5-20250929",
        help="Model name.",
    )
    parser.add_argument(
        "--prompt_path",
        required=True,
        help=(
            "Relative path under prompt/, e.g. 'chain' or 'chain/q1.txt'. "
            "Absolute paths also work."
        ),
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=1024,
        help="Maximum number of output tokens.",
    )
    parser.add_argument(
        "--system",
        default=None,
        help="Optional system prompt.",
    )
    parser.add_argument(
        "--extensions",
        nargs="+",
        default=[".txt", ".md"],
        help="Prompt file extensions to load when a directory is given.",
    )
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    prompt_root = base_dir / "prompt"
    result_root = base_dir / "result"

    input_path = Path(args.prompt_path)
    if not input_path.is_absolute():
        input_path = prompt_root / input_path

    allowed_suffixes = {ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in args.extensions}
    prompt_files = find_prompt_files(input_path, allowed_suffixes)

    client = FactChatClient()

    print(f"Prompt root : {prompt_root}")
    print(f"Result root : {result_root}")
    print(f"Running {len(prompt_files)} prompt file(s)...\n")

    for idx, prompt_file in enumerate(prompt_files, start=1):
        print(f"[{idx}/{len(prompt_files)}] {prompt_file}")

        prompt_text = read_prompt_file(prompt_file)
        response_json, extracted_text = run_one_prompt(
            client=client,
            provider=args.provider,
            model=args.model,
            prompt_text=prompt_text,
            max_tokens=args.max_tokens,
            system_prompt=args.system,
        )

        save_result(
            result_root=result_root,
            prompt_root=prompt_root,
            prompt_file=prompt_file,
            response_json=response_json,
            extracted_text=extracted_text,
        )

        print("Saved.")
        print(f"Output preview: {extracted_text[:120]}\n")

    print("Done.")


if __name__ == "__main__":
    main()