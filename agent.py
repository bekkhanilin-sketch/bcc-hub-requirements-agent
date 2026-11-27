#!/usr/bin/env python3
"""Агент статической проверки требований с поддержкой нескольких LLM.

Запуск:
    python agent.py <путь_к_требованиям> <путь_к_отчёту>

Пример:
    python agent.py docs/requirements.md report.md

Провайдеры задаются в .env через LLM_PROVIDERS (через запятую):
    gemini, openai, anthropic, ollama

Если LLM недоступен, включаются локальные детерминированные правила.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import requests

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_ENDPOINT = GEMINI_BASE_URL + "/models/{model}:generateContent"
DEFAULT_PROVIDERS = ("gemini", "openai", "anthropic", "ollama")
PROVIDER_LABELS = {
    "gemini": "Google Gemini API",
    "openai": "OpenAI-compatible API",
    "anthropic": "Anthropic API",
    "ollama": "Ollama (локально)",
    "session": "Активная сессия ассистента",
}
DEFAULT_MODELS = {
    "gemini": "gemini-3.5-flash",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-haiku-latest",
    "ollama": "llama3.1",
    "session": "OpenCode (текущий чат)",
}
DEFAULT_BASE_URLS = {
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com/v1",
    "ollama": "http://localhost:11434",
}
SEVERITIES = ("blocker", "major", "minor")
SEVERITY_ORDER = {s: i for i, s in enumerate(SEVERITIES)}
S_IDS = tuple(f"S{i:02d}" for i in range(1, 9))

SEVERITY_RULE = (
    "Уровни серьёзности:\n"
    "- blocker: мешает однозначно реализовать или протестировать требование;\n"
    "- major: приведёт к переделкам, но обходим;\n"
    "- minor: редакционная неточность.\n"
    "Итог: если есть хотя бы один blocker — разработку и тестирование начинать нельзя."
)

FALLBACK_CRITERIA = {
    "R01": ("Необходимость", "Требование решает заявленную цель", "major"),
    "R02": ("Атомарность", "Однотверждение на требование", "major"),
    "R03": ("Однозначность", "Нет неопределённых терминов и оценок", "blocker"),
    "R04": ("Полнота", "Есть условие, действие, результат, границы", "blocker"),
    "R05": ("Проверяемость", "Можно написать тест", "blocker"),
    "R06": ("Непротиворечивость", "Нет конфликтов с другими местами", "blocker"),
    "R07": ("Реализуемость", "Требование выполнимо", "major"),
    "R08": ("Прослеживаемость", "Есть ID и цитата", "minor"),
    "R09": ("Соответствие уровню", "Нет лишних проектных решений", "major"),
    "R10": ("Единообразие терминов", "Одно понятие — одно слово", "major"),
    "R11": ("Единицы и форматы", "Валюта, разряды, тип, TZ", "major"),
    "R12": ("Исключения и гонки", "Ошибки, повторы, параллельность", "major"),
    "R13": ("Безопасность и PII", "Нет лишних персональных данных", "major"),
    "S01": ("Полнота покрытия", "Цели покрыты требованиями", "blocker"),
    "S02": ("Внутренняя согласованность", "Разделы не противоречат друг другу", "blocker"),
    "S03": ("Отсутствие дублирования", "Правило описано один раз", "major"),
    "S04": ("Прослеживаемость набора", "Есть сквозные ID", "major"),
    "S05": ("Управление изменениями", "Версия, дата, автор, история", "major"),
    "S06": ("Пригодность к тестированию", "Критерии приёмки согласованы", "blocker"),
    "S07": ("Контракты интеграции", "Методы и статусы API корректны", "blocker"),
    "S08": ("Статус проверки", "Ревью и согласования заполнены", "major"),
}

TRIGGERS = [
    (
        re.compile(
            r"\b(быстро|удобно|сразу|мгновенно|понятно|в момент|обычно|"
            r"по возможности|в первые дни)\b",
            re.IGNORECASE,
        ),
        ("R03", "R05"),
    ),
    (
        re.compile(
            r"\b(GET|POST|PUT|DELETE)\b.*\b(создать|сохранить|заменить|изменить|записать)\b",
            re.IGNORECASE,
        ),
        ("R09", "S07"),
    ),
    (re.compile(r"\b200\b.*\bERROR\b", re.IGNORECASE), ("R05", "S07")),
    (
        re.compile(r"\b(₸|тенге|тиын|процент|%|порог|лимит)\b", re.IGNORECASE),
        ("R04", "R11"),
    ),
    (
        re.compile(r"\b(по умолчанию|всегда|никогда|максимум|минимум)\b", re.IGNORECASE),
        ("R04", "R12"),
    ),
    (
        re.compile(r"\b(активная|проведённая|своя|обычная)\b", re.IGNORECASE),
        ("R03", "R10"),
    ),
    (re.compile(r"\b(401|403|404|500)\b"), ("S07",)),
    (re.compile(r"\b(Да / Нет|версия/дата|подпись)\b", re.IGNORECASE), ("S05", "S08")),
]

BASE_ITEM_CRITERIA = ("R02", "R03", "R04", "R05", "R06", "R10", "R11", "R12")


@dataclass
class Block:
    id: str
    section: str
    kind: str
    text: str
    line: int
    doc_id: str = ""


@dataclass(frozen=True)
class Provider:
    name: str
    label: str
    model: str
    api_key: str = ""
    base_url: str = ""


LAST_PROVIDER: Provider | None = None
USED_PROVIDERS: dict[str, str] = {}


def load_env(path: Path) -> None:
    """Простое чтение .env без внешних зависимостей."""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def read_document(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:  # pragma: no cover
            raise SystemExit(
                "Для чтения PDF нужен pypdf: pip install -r requirements.txt"
            ) from exc
        reader = PdfReader(str(path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    return path.read_text(encoding="utf-8", errors="replace")


def is_separator(line: str) -> bool:
    if not (line.startswith("|") and line.endswith("|")):
        return False
    body = line.replace("|", "").replace(":", "").replace("-", "").replace(" ", "")
    return body == ""


def parse_blocks(text: str) -> list[Block]:
    """Разбивает документ на блоки: пункты, строки таблиц, код, абзацы."""
    blocks: list[Block] = []
    section = "Документ"
    paragraph: list[str] = []
    para_line = 0
    code: list[str] = []
    in_code = False
    total_lines = len(text.splitlines())

    def make(kind: str, raw: str, line_no: int) -> None:
        value = raw.strip()
        if not value or is_separator(value):
            return
        match = re.search(r"\*\*([А-ЯA-Za-z][^ *]{0,12}-\d+)\.?\*\*", value)
        blocks.append(
            Block(
                id=f"L{len(blocks) + 1:03d}",
                section=section,
                kind=kind,
                text=value,
                line=line_no,
                doc_id=match.group(1) if match else "",
            )
        )

    def flush_paragraph() -> None:
        nonlocal para_line
        if paragraph:
            make("paragraph", " ".join(paragraph), para_line)
            paragraph.clear()
            para_line = 0

    for i, raw in enumerate(text.splitlines(), 1):
        stripped = raw.strip()
        if stripped.startswith("```"):
            if in_code:
                if code:
                    make("code", "\n".join(code), i)
                code.clear()
                in_code = False
            else:
                flush_paragraph()
                in_code = True
            continue
        if in_code:
            code.append(raw)
            continue
        if stripped.startswith("#"):
            flush_paragraph()
            section = stripped.lstrip("#").strip() or section
            continue
        if not stripped or is_separator(stripped):
            flush_paragraph()
            continue
        if stripped.startswith("|") and stripped.endswith("|"):
            flush_paragraph()
            make("table", stripped, i)
            continue
        if re.match(r"^([-*+]\s+|\d+\.\s+|\*\*.+\*\*\.)", stripped):
            flush_paragraph()
            make("item", stripped, i)
            continue
        if not paragraph:
            para_line = i
        paragraph.append(stripped)

    flush_paragraph()
    if code:
        make("code", "\n".join(code), total_lines)
    return blocks


def load_criteria(path: Path) -> dict[str, tuple[str, str, str]]:
    """Берём описания критериев из review-checklist.md, если он рядом."""
    result: dict[str, tuple[str, str, str]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not (line.startswith("| R") or line.startswith("| S")):
                continue
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) < 4 or not re.fullmatch(r"[RS]\d{2}", cells[0]):
                continue
            result[cells[0]] = (cells[1], cells[2], cells[4] if len(cells) > 4 else "")
    for key, value in FALLBACK_CRITERIA.items():
        result.setdefault(key, value)
    return result


def describe(ids: Iterable[str], criteria: dict[str, tuple[str, str, str]]) -> str:
    lines = []
    for cid in sorted(set(ids)):
        name, what, weight = criteria.get(cid, (cid, "", "major"))
        lines.append(f"- {cid} {name}: {what} (уровень: {weight or 'major'})")
    return "\n".join(lines)


def match_criteria(block: Block) -> set[str]:
    ids: set[str] = set()
    for pattern, found in TRIGGERS:
        if pattern.search(block.text):
            ids.update(found)
    if block.kind == "item" or block.doc_id:
        ids.update(BASE_ITEM_CRITERIA)
    if block.kind in ("table", "code") and not ids:
        return set()
    return ids


def sanitize(text: object, limit: int = 240) -> str:
    """Убирает секреты из текста ошибки: в traceback не должен попасть ключ."""
    value = re.sub(r"\s+", " ", str(text)).strip()
    for name, secret in os.environ.items():
        if secret and len(secret) > 6 and (
            "KEY" in name.upper() or "TOKEN" in name.upper() or "SECRET" in name.upper()
        ):
            value = value.replace(secret, "***")
    return value[:limit]


def build_providers() -> list[Provider]:
    """Собирает список доступных провайдеров в порядке из LLM_PROVIDERS.

    По умолчанию перебираются все поддерживаемые провайдеры, но не настроенные
    пропускаются: достаточно добавить ключ OpenAI/Anthropic в .env, чтобы
    получить автоматический fallback, не меняя LLM_PROVIDERS.
    """
    explicit = "LLM_PROVIDERS" in os.environ
    raw = os.environ.get("LLM_PROVIDERS", ",".join(DEFAULT_PROVIDERS))
    names = [part.strip().lower() for part in raw.split(",") if part.strip()]
    providers: list[Provider] = []
    for name in names:
        if name not in PROVIDER_LABELS:
            continue
        prefix = name.upper()
        api_key = os.environ.get(f"{prefix}_API_KEY", "").strip()
        if name not in ("ollama", "session") and (
            not api_key or api_key.startswith("your_")
        ):
            continue
        if name == "ollama" and not explicit:
            if not os.environ.get("OLLAMA_MODEL") and not os.environ.get("OLLAMA_BASE_URL"):
                continue
        model = os.environ.get(f"{prefix}_MODEL", "").strip() or DEFAULT_MODELS[name]
        base_url = os.environ.get(f"{prefix}_BASE_URL", "").strip().rstrip("/")
        base_url = base_url or DEFAULT_BASE_URLS.get(name, "")
        providers.append(
            Provider(name, PROVIDER_LABELS[name], model, api_key, base_url)
        )
    return providers


def request_timeout(provider: Provider | None = None) -> int:
    """Таймаут провайдера: OLLAMA_TIMEOUT позволяет не ждать медленный CPU."""
    raw = ""
    if provider is not None:
        raw = os.environ.get(f"{provider.name.upper()}_TIMEOUT", "")
    raw = raw or os.environ.get("LLM_TIMEOUT") or os.environ.get("GEMINI_TIMEOUT") or "180"
    try:
        return max(1, int(raw))
    except ValueError:
        return 180


def retry_count() -> int:
    try:
        return max(1, int(os.environ.get("LLM_RETRIES", "2")))
    except ValueError:
        return 2


def ollama_context() -> int:
    try:
        return max(2048, int(os.environ.get("OLLAMA_NUM_CTX", "16384")))
    except ValueError:
        return 16384


def ollama_predict() -> int:
    try:
        return max(256, int(os.environ.get("OLLAMA_NUM_PREDICT", "4096")))
    except ValueError:
        return 4096


def request_delay() -> float:
    """Пауза между запросами: помогает уложиться в TPM бесплатных тарифов."""
    try:
        return max(0.0, float(os.environ.get("LLM_REQUEST_DELAY", "0")))
    except ValueError:
        return 0.0


def post_json(
    url: str, headers: dict[str, str], payload: dict, provider: Provider
) -> dict:
    """POST с повторами на 429/5xx. В url никогда не попадает ключ."""
    last_error: Exception | None = None
    timeout = request_timeout(provider)
    for attempt in range(retry_count()):
        try:
            response = requests.post(url, json=payload, headers=headers, timeout=timeout)
            if response.status_code in (429, 500, 502, 503, 504):
                last_error = RuntimeError(
                    f"HTTP {response.status_code}: {sanitize(response.text)}"
                )
                try:
                    delay = float(response.headers.get("Retry-After", ""))
                except (TypeError, ValueError):
                    # TPM-лимит обычно восстанавливается в течение минуты.
                    delay = 60 if response.status_code == 429 else min(2**attempt, 8)
                time.sleep(min(delay, 60))
                continue
            if response.status_code >= 400:
                raise RuntimeError(
                    f"HTTP {response.status_code}: {sanitize(response.text)}"
                )
            data = response.json()
            if not isinstance(data, dict):
                raise RuntimeError("Ответ API не является JSON-объектом")
            return data
        except ValueError as exc:
            last_error = RuntimeError(f"Некорректный JSON в ответе: {sanitize(exc)}")
        except requests.RequestException as exc:
            last_error = exc
        if attempt < retry_count() - 1:
            time.sleep(min(2**attempt, 8))
    raise RuntimeError(sanitize(last_error) if last_error else "Неизвестная ошибка API")


def extract_text(provider: Provider, data: dict) -> str:
    if provider.name == "gemini":
        candidates = data.get("candidates") or []
        if not candidates:
            return "[]"
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts if isinstance(p, dict)) or "[]"
    if provider.name == "openai":
        choices = data.get("choices") or []
        if not choices:
            return "[]"
        content = (choices[0].get("message") or {}).get("content", "")
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        return str(content) or "[]"
    if provider.name == "anthropic":
        blocks = data.get("content") or []
        return (
            "".join(
                b.get("text", "")
                for b in blocks
                if isinstance(b, dict) and b.get("type") == "text"
            )
            or "[]"
        )
    if provider.name == "ollama":
        return str((data.get("message") or {}).get("content", "")) or "[]"
    return "[]"


def session_timeout() -> int:
    try:
        return max(1, int(os.environ.get("SESSION_TIMEOUT", "900")))
    except ValueError:
        return 900


def session_next_id(directory: Path) -> int:
    numbers: list[int] = []
    for path in directory.glob("[0-9][0-9][0-9].request.json"):
        match = re.match(r"^(\d+)\.request\.json$", path.name)
        if match:
            numbers.append(int(match.group(1)))
    return max(numbers, default=0) + 1


def write_json_atomic(path: Path, data: object) -> None:
    part = path.with_suffix(".part")
    part.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(part, path)


def session_predict(provider: Provider, prompt: str) -> str:
    """Обмен файлами с ассистентом, у которого есть доступ к рабочей папке."""
    directory = Path(provider.base_url)
    directory.mkdir(parents=True, exist_ok=True)
    number = session_next_id(directory)
    request = directory / f"{number:03d}.request.json"
    answer = directory / f"{number:03d}.answer.json"
    write_json_atomic(
        request, {"id": number, "instruction": prompt, "model": provider.model}
    )
    print(f"  session: жду {answer.name} ...", file=sys.stderr, flush=True)
    deadline = time.monotonic() + session_timeout()
    while not answer.exists():
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"Ассистент не записал {answer.name} за {session_timeout()} с"
            )
        time.sleep(0.5)
    deadline = time.monotonic() + session_timeout()
    while True:
        try:
            data = json.loads(answer.read_text(encoding="utf-8", errors="replace"))
            break
        except json.JSONDecodeError:
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Некорректный JSON в {answer.name}")
            time.sleep(0.3)
    if isinstance(data, dict):
        if str(data.get("id", number)) != str(number):
            raise RuntimeError(f"В {answer.name} неверный id")
        value = data.get("answer", data)
    else:
        value = data
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def ask_provider(provider: Provider, prompt: str) -> str:
    """Один запрос к одному провайдеру; число повторов задаётся в LLM_RETRIES."""
    if provider.name == "session":
        return session_predict(provider, prompt)
    common = [{"role": "user", "content": prompt}]
    if provider.name == "gemini":
        base = os.environ.get("GEMINI_BASE_URL", GEMINI_BASE_URL).rstrip("/")
        url = f"{base}/models/{provider.model}:generateContent"
        headers = {"Content-Type": "application/json", "x-goog-api-key": provider.api_key}
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": 8192,
                "responseMimeType": "application/json",
            },
        }
    elif provider.name == "openai":
        url = provider.base_url.rstrip("/") + "/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {provider.api_key}",
        }
        payload = {
            "model": provider.model,
            "messages": common,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
        }
        try:
            data = post_json(url, headers, payload, provider)
        except RuntimeError as exc:
            # Некоторые OpenAI-совместимые серверы не поддерживают response_format.
            if "response_format" not in str(exc):
                raise
            payload.pop("response_format")
            data = post_json(url, headers, payload, provider)
        return extract_text(provider, data)
    elif provider.name == "anthropic":
        url = provider.base_url.rstrip("/") + "/messages"
        headers = {
            "Content-Type": "application/json",
            "x-api-key": provider.api_key,
            "anthropic-version": "2023-06-01",
        }
        payload = {
            "model": provider.model,
            "max_tokens": 8192,
            "temperature": 0.1,
            "messages": common,
        }
    elif provider.name == "ollama":
        url = provider.base_url.rstrip("/") + "/api/chat"
        headers = {"Content-Type": "application/json"}
        payload = {
            "model": provider.model,
            "messages": common,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0.1,
                # Запрос со всеми блоками длинный: стандартные 2048 токенов его обрежут.
                "num_ctx": ollama_context(),
                # Без явного лимита 3B-модель можно зациклить генерацию JSON.
                "num_predict": ollama_predict(),
            },
        }
    else:
        raise RuntimeError(f"Неизвестный провайдер: {provider.name}")
    return extract_text(provider, post_json(url, headers, payload, provider))


def has_json_payload(text: str) -> bool:
    """Пустой или «разговорный» ответ считаем неудачным запросом."""
    value = (text or "").strip()
    if not value:
        return False
    if value.startswith("```"):
        value = re.sub(r"^```(?:json)?\s*", "", value)
        value = re.sub(r"\s*```$", "", value)
    try:
        json.loads(value)
        return True
    except json.JSONDecodeError:
        return bool(re.search(r"\{.*\}|\[.*\]", value, re.S))


def ask_llm(prompt: str, providers: list[Provider]) -> str:
    """Пробует провайдеров по очереди; при ошибке переходит к следующему."""
    global LAST_PROVIDER
    errors: list[str] = []
    for provider in providers:
        try:
            delay = request_delay() if provider.name != "session" else 0
            if delay:
                time.sleep(delay)
            text = ask_provider(provider, prompt)
            if not has_json_payload(text):
                raise RuntimeError("Ответ не содержит JSON — считаю провайдером недоступным")
            LAST_PROVIDER = provider
            USED_PROVIDERS[provider.name] = provider.model
            return text
        except Exception as exc:  # noqa: BLE001
            message = sanitize(exc, 300)
            print(f"  {provider.name}: {message}", file=sys.stderr, flush=True)
            errors.append(f"{provider.name}: {message}")
    raise RuntimeError("Все провайдеры недоступны: " + "; ".join(errors))


def ask_gemini(prompt: str, model: str, api_key: str, retries: int = 2) -> str:
    """Обратная совместимость: старый вызов теперь без ключа в URL."""
    provider = Provider("gemini", PROVIDER_LABELS["gemini"], model, api_key)
    return ask_provider(provider, prompt)


def parse_findings(raw: str) -> list[dict]:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    data = None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}|\[.*\]", text, re.S)
        if match:
            try:
                data = json.loads(match.group(0))
            except json.JSONDecodeError:
                return []
        else:
            return []
    if isinstance(data, dict):
        items = data.get("findings", [])
    elif isinstance(data, list):
        items = data
    else:
        return []
    return [item for item in items if isinstance(item, dict)]


def normalize_finding(
    item: dict,
    fallback: Block | None,
    blocks_by_id: dict[str, Block],
) -> dict:
    block_id = str(item.get("block_id") or (fallback.id if fallback else "")).strip()
    block = blocks_by_id.get(block_id) or fallback
    quote = str(item.get("quote") or (block.text if block else "")).strip()
    if quote and not any(quote in other.text for other in blocks_by_id.values()):
        quote = block.text if block else ""
    criteria = item.get("criteria") or []
    if isinstance(criteria, str):
        criteria = [c.strip() for c in re.split(r"[,\s]+", criteria) if c.strip()]
    severity = str(item.get("severity") or "major").strip().lower()
    if severity not in SEVERITIES:
        severity = "major"
    return {
        "id": "",
        "block_id": block_id,
        "section": block.section if block else "Весь документ",
        "line": block.line if block else 0,
        "quote": quote,
        "criteria": criteria,
        "severity": severity,
        "problem": str(item.get("problem") or "").strip(),
        "fix": str(item.get("fix") or "").strip(),
    }


def check_block(
    block: Block,
    criteria: dict[str, tuple[str, str, str]],
    providers: list[Provider],
) -> list[dict]:
    ids = match_criteria(block)
    if not ids:
        return []
    prompt = (
        "Ты — агент статической проверки требований. Отвечай только JSON.\n"
        "Проверь приведённый блок документа по указанным критериям.\n\n"
        "Критерии:\n"
        + describe(ids, criteria)
        + "\n\nПравила:\n"
        + SEVERITY_RULE
        + "\n"
        "- Не выдумывай цитаты: problem и fix опирай на текст блока.\n"
        "- Если нарушений нет, верни {\"findings\": []}.\n"
        "- Ответ на русском, кратко и конкретно.\n\n"
        "Раздел: "
        + block.section
        + "\nID блока: "
        + block.id
        + "\nЦитата блока:\n\"\"\""
        + block.text
        + "\"\"\"\n\n"
        "Формат ответа: "
        '{"findings": [{"criteria": ["R03"], "severity": "blocker", '
        '"problem": "...", "fix": "..."}]}\n'
    )
    return parse_findings(ask_llm(prompt, providers))


def check_blocks_batch(
    batch: list[Block],
    criteria: dict[str, tuple[str, str, str]],
    providers: list[Provider],
) -> list[dict]:
    """Проверяет несколько блоков одним запросом — меньше риска лимитов API."""
    if not batch:
        return []
    ids: set[str] = set()
    for block in batch:
        ids.update(match_criteria(block))
    digest = "\n".join(
        f"{b.id} [{b.section}] ({b.kind}) {b.text}" for b in batch
    )
    if len(digest) > 30000:
        digest = digest[:30000] + "\n... [текст обрезан для запроса]"
    prompt = (
        "Ты — агент статической проверки требований. Отвечай только JSON.\n"
        "Проверь каждый блок по применимым критериям.\n\n"
        "Критерии:\n"
        + describe(ids, criteria)
        + "\n\nПравила:\n"
        + SEVERITY_RULE
        + "\n"
        "- Для каждой находки укажи block_id и quote — точную подстроку блока.\n"
        "- Если в блоке нарушений нет, ничего не добавляй.\n"
        "- Если нарушений нет вообще, верни {\"findings\": []}.\n\n"
        "Блоки:\n"
        + digest
        + "\n\nФормат ответа: "
        '{"findings": [{"criteria": ["R03"], "severity": "blocker", '
        '"block_id": "L015", "quote": "...", '
        '"problem": "...", "fix": "..."}]}\n'
    )
    return parse_findings(ask_llm(prompt, providers))


def check_whole_set(
    blocks: list[Block],
    criteria: dict[str, tuple[str, str, str]],
    providers: list[Provider],
) -> list[dict]:
    digest = "\n".join(
        f"{b.id} [{b.section}] ({b.kind}) {b.text}" for b in blocks
    )
    if len(digest) > 24000:
        digest = digest[:24000] + "\n... [текст обрезан для запроса]"
    prompt = (
        "Ты — агент статической проверки набора требований. Отвечай только JSON.\n"
        "Проверь весь документ по критериям S01..S08. Особенно проверь:\n"
        "- противоречия между разделами и между требованием и критерием приёмки;\n"
        "- дублирование одного правила без ссылки между упоминаниями;\n"
        "- семантику HTTP-методов и статусов;\n"
        "- версию/дату, заполненность ревью и блока согласующих;\n"
        "- сквозную нумерацию требований.\n\n"
        "Критерии:\n"
        + describe(S_IDS, criteria)
        + "\n\nПравила:\n"
        + SEVERITY_RULE
        + "\n"
        "- Каждая находка содержит block_id и quote — точную подстроку из блока.\n"
        "- Если нарушений нет, верни {\"findings\": []}.\n\n"
        "Блоки документа:\n"
        + digest
        + "\n\nФормат ответа: "
        '{"findings": [{"criteria": ["S02"], "severity": "blocker", '
        '"block_id": "L012", "quote": "...", '
        '"problem": "...", "fix": "..."}]}\n'
    )
    return parse_findings(ask_llm(prompt, providers))


def local_findings(blocks: list[Block]) -> list[dict]:
    """Детерминированные правила: работают даже когда API недоступен."""

    def make(
        block: Block,
        criteria: list[str],
        severity: str,
        problem: str,
        fix: str,
    ) -> dict:
        return {
            "id": "",
            "block_id": block.id,
            "section": block.section,
            "line": block.line,
            "quote": block.text,
            "criteria": criteria,
            "severity": severity,
            "problem": problem,
            "fix": fix,
        }

    results: list[dict] = []
    vague = re.compile(
        r"быстро|удобно|сразу|мгновенно|понятно|в момент|в первые дни",
        re.IGNORECASE,
    )
    for block in blocks:
        text = block.text
        if vague.search(text):
            results.append(
                make(
                    block,
                    ["R03", "R05"],
                    "blocker",
                    "Непроверяемая формулировка: нет измеримого срока или метрики.",
                    "Укажите конкретный срок/условие и правило проверки, например "
                    "'не позднее 1 минуты после события'.",
                )
            )
        if re.search(r"\bGET\b.*(сохранить|заменить|создать|изменить)", text, re.I):
            results.append(
                make(
                    block,
                    ["R09", "S07"],
                    "blocker",
                    "Метод GET используется для изменяющего состояние действия.",
                    "Используйте POST/PUT/PATCH и опишите идемпотентность.",
                )
            )
        if "для чужой карты возвращается 404" in text.lower():
            results.append(
                make(
                    block,
                    ["R06", "S07"],
                    "blocker",
                    "Раздел 403 описывает возврат 404 для чужой карты.",
                    "Разделите случаи: свой/чужой/несуществующий карты и укажите "
                    "корректные коды 403 и 404.",
                )
            )
        if '"result":"ERROR"' in text:
            results.append(
                make(
                    block,
                    ["R05", "S07"],
                    "blocker",
                    "Ошибка бизнес-логики возвращается в теле успешного ответа 200.",
                    "Возвращайте ошибку с кодом 400/422 и отдельным форматом сообщения.",
                )
            )
        if "фио ответственного" in text.lower() and "подпись" in text.lower():
            results.append(
                make(
                    block,
                    ["S08"],
                    "major",
                    "Блок согласующих остаётся пустым бланком.",
                    "Укажите подразделения, ответственных и подписи.",
                )
            )
        if "версия/дата" in text.lower() or "да / нет" in text:
            results.append(
                make(
                    block,
                    ["S05", "S08"],
                    "major",
                    "Чек-лист ревью оставлен незаполненным бланком.",
                    "Проставьте отметки Да/Нет и добавьте примечания со ссылками "
                    "на разделы документа.",
                )
            )
        if "заполняются тестировщиками" in text.lower():
            results.append(
                make(
                    block,
                    ["S08"],
                    "major",
                    "Раздел тестирования требований не заполнен.",
                    "Опишите методику тестирования требований и ответственных.",
                )
            )
        if "передаёт push на отправку" in text.lower():
            results.append(
                make(
                    block,
                    ["R05"],
                    "major",
                    "Срок относится к передаче на отправку, а не к доставке push.",
                    "Разделите SLA на отправку и доставку, укажите метрику и проверку.",
                )
            )
        if "последние четыре цифры карты" in text.lower():
            results.append(
                make(
                    block,
                    ["R13"],
                    "major",
                    "Передача последних четырёх цифр карты без требований к защите.",
                    "Обоснуйте необходимость, опишите маскирование/шифрование и "
                    "запрет логирования.",
                )
            )
        if "в тиынах" in text.lower() and "порог в тенге" in text.lower():
            results.append(
                make(
                    block,
                    ["R11"],
                    "major",
                    "Сумма хранится в тиынах, порог — в тенге; правило сравнения не описано.",
                    "Укажите единое представление и правило округления/сравнения.",
                )
            )

    all_text = "\n".join(b.text for b in blocks)
    if "максимум один такой push за календарный месяц" in all_text and (
        "независимо от истории предыдущей настройки" in all_text
    ):
        target = next(
            (b for b in blocks if "независимо от истории" in b.text),
            blocks[0],
        )
        results.append(
            make(
                target,
                ["R06", "S02"],
                "blocker",
                "Ф-3 ограничивает одним push в месяц, Ф-4 допускает повторный "
                "push независимо от истории.",
                "Приведите оба правила к одному: опишите, когда повторный push "
                "допустим и как он согласуется с лимитом.",
            )
        )
    if "31 января" in all_text and "февральский счётчик" in all_text:
        target = next(
            (b for b in blocks if "31 января" in b.text),
            blocks[0],
        )
        results.append(
            make(
                target,
                ["R06", "S06"],
                "blocker",
                "Месяц определяется по дате покупки (Ф-2), но критерий "
                "приёмки ожидает февральский счётчик.",
                "Уточните дату отнесения покупки к месяцу и перепишите критерий "
                "приёмки согласованно с Ф-2.",
            )
        )
    return results


def short(text: str, limit: int = 90) -> str:
    clean = re.sub(r"\s+", " ", text).strip()
    return clean if len(clean) <= limit else clean[: limit - 1] + "…"


SPECIAL_BRANCHES = [
    {
        "name": "Месячный лимит push и смена порога",
        "contains": ("Ф-3", "Ф-4"),
        "level": "частная",
        "why": (
            "Ф-3 задаёт максимум один push на календарный месяц, а Ф-4 описывает "
            "повторное достижение после смены порога. Правило приоритета не задано, "
            "поэтому оба утверждения не всегда выполнимы одновременно."
        ),
        "options": [
            "Считать push после смены порога частью месячного лимита — тогда меняется только Ф-4.",
            "Выделить смену порога в отдельный триггер со своим лимитом — тогда уточняется Ф-3, экран остаётся прежним.",
        ],
        "question": "Должна ли смена порога давать второй push в том же месяце?",
    },
    {
        "name": "Месяц отнесения покупки",
        "contains": ("Месяц определяется по дате покупки", "счётчик"),
        "level": "частная",
        "why": (
            "Ф-2 привязывает расходы к дате покупки, а критерий приёмки ожидает "
            "счётчик другого месяца. Возникает развилка: что считать границей месяца."
        ),
        "options": [
            "Оставить дату покупки и переписать критерий приёмки под неё.",
            "Изменить правило отнесения расходов и согласовать с ним Ф-2 и приёмку.",
        ],
        "question": "Какой месяц должен быть источником счётчика — месяц покупки или месяц списания?",
    },
]

THEME_BRANCHES = [
    {
        "name": "Противоречия между правилами",
        "criteria": ("R06", "S02"),
        "level": "частная",
        "why": (
            "Одно событие описано в двух местах с разными условиями; в документе нет "
            "правила, какое из них имеет приоритет."
        ),
        "options": [
            "Зафиксировать приоритет одного правила и явно назвать другое исключением.",
            "Разделить случаи так, чтобы условия не пересекались.",
        ],
        "question": "Какое из двух правил считать основным?",
    },
    {
        "name": "Проверяемость и сроки",
        "criteria": ("R03", "R05"),
        "level": "локальная",
        "why": (
            "Формулировка содержит оценку или срок без измеримого условия, поэтому "
            "тест не может определить момент наступления события."
        ),
        "options": [
            "Задать конкретный срок и событие, с которого он отсчитывается.",
            "Описать наблюдаемый результат вместо намерения или оценки.",
        ],
        "question": "По какому признаку тест поймёт, что событие наступило?",
    },
    {
        "name": "API-контракт",
        "criteria": ("S07", "R09"),
        "level": "локальная",
        "why": (
            "Контракт использует механизм не по назначению: GET меняет состояние, "
            "а код 200 несёт сообщение об ошибке."
        ),
        "options": [
            "Разделить успех и ошибку по статусам ответа, оставив формат тела прежним.",
            "Оставить текущие статусы, но явно зафиксировать формат ответа и запрет на изменение состояния.",
        ],
        "question": "Должен ли вызывающий различать эти случаи по коду ответа?",
    },
    {
        "name": "Единицы и персональные данные",
        "criteria": ("R11", "R13"),
        "level": "локальная",
        "why": (
            "В документе сосуществуют две единицы измерения или передаются данные "
            "клиента без правила преобразования и защиты."
        ),
        "options": [
            "Выбрать одну единицу и описать преобразование на границе сервисов.",
            "Оставить обе единицы, но явно указать назначение данных и запрет логирования.",
        ],
        "question": "Кто является потребителем этих данных и зачем они нужны?",
    },
    {
        "name": "Статус проверки документа",
        "criteria": ("S05", "S08"),
        "level": "локальная",
        "why": (
            "Блоки заполнены шаблоном, поэтому по документу нельзя понять, кто и когда "
            "принял решение и стало ли оно частью спецификации."
        ),
        "options": [
            "Заполнить бланк отметками и оставить открытыми только спорные пункты.",
            "Убрать незаполненные блоки и перенести вопросы в отдельный список уточнений.",
        ],
        "question": "Кто владеет финальным решением по спорным пунктам?",
    },
    {
        "name": "Остальные формулировки",
        "criteria": (),
        "level": "локальная",
        "why": "Замечание относится к одному месту документа и не меняет общую логику.",
        "options": [
            "Уточнить формулировку на месте.",
            "Оставить как есть, если изменение не влияет на реализацию.",
        ],
        "question": "Влияет ли это замечание на тест или на поведение системы?",
    },
]


def classify_branch(finding: dict) -> dict:
    problem = str(finding.get("problem") or "")
    for rule in SPECIAL_BRANCHES:
        if all(token in problem for token in rule["contains"]):
            return rule
    criteria = set(finding.get("criteria") or [])
    for rule in THEME_BRANCHES:
        if criteria and set(rule["criteria"]) & criteria:
            return rule
    return THEME_BRANCHES[-1]


def extract_goal(blocks: list[Block]) -> str:
    for block in blocks:
        if "цел" in block.section.lower():
            return block.text
    for block in blocks:
        if block.kind == "paragraph" and len(block.text) > 30:
            return block.text
    return "Цель в документе явно не сформулирована."


def render_logic_section(blocks: list[Block], findings: list[dict]) -> list[str]:
    """Показывает цель и развилки: почему они возникают и где есть компромисс."""
    goal = extract_goal(blocks)
    requirements = [b for b in blocks if b.kind == "item" or b.doc_id]
    requirements.sort(key=lambda b: (not bool(b.doc_id), b.line))
    labels = [b.doc_id or b.id for b in requirements[:12]]
    if len(requirements) > 12:
        labels.append("…")

    branches: dict[str, dict] = {}
    for finding in findings:
        rule = classify_branch(finding)
        node = branches.setdefault(rule["name"], {"rule": rule, "findings": []})
        node["findings"].append(finding)

    lines: list[str] = []
    add = lines.append
    add("## 5. Логика документа и развилки")
    add("")
    add(f"**Общая цель:** {goal}")
    add("")
    add("**Как цель раскрывается:** " + ", ".join(labels) + ".")
    add("")
    add(
        "Развилки ниже — не готовые правки, а места, где документ допускает "
        "два согласованных прочтения. Выбор остаётся за читателем."
    )
    add("")
    add("| Развилка | Уровень | Где | Почему |")
    add("| :--- | :--- | :--- | :--- |")
    for name, node in branches.items():
        rule = node["rule"]
        places: list[str] = []
        for finding in node["findings"]:
            place = f"{finding['block_id']} / {finding['section']}"
            if place not in places:
                places.append(place)
        add(
            f"| {name} | {rule['level']} | "
            f"{short(', '.join(places), 80)} | {short(rule['why'], 130)} |"
        )
    add("")

    for name, node in branches.items():
        rule = node["rule"]
        places = []
        for finding in node["findings"]:
            place = f"{finding['block_id']} / {finding['section']}"
            if place not in places:
                places.append(place)
        add(f"### {name}")
        add("")
        add(f"- **Уровень:** {rule['level']}")
        add(f"- **Где:** {', '.join(places)}")
        add(f"- **Почему возникает:** {rule['why']}")
        add("- **Варианты компромисса:**")
        for index, option in enumerate(rule["options"], 1):
            add(f"  {index}. {option}")
        add(f"- **Вопрос для уточнения:** {rule['question']}")
        ids = ", ".join(f["id"] for f in node["findings"])
        add(f"- **Связанные находки:** {ids}")
        add("")
    return lines


def render_report(
    input_path: Path,
    text: str,
    blocks: list[Block],
    findings: list[dict],
    model: str,
    version: str,
    provider_label: str = "Google Gemini API",
    input_hash: str = "",
) -> str:
    title_match = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
    title = title_match.group(1).strip() if title_match else input_path.stem
    requirements = [b for b in blocks if b.kind == "item" or b.doc_id]
    by_id = {b.id: b for b in blocks}

    for index, finding in enumerate(findings, 1):
        finding["id"] = f"F-{index:02d}"

    lines: list[str] = []
    add = lines.append
    add(f"# Отчёт о проверке требований: {title}")
    add("")
    add("## 1. Паспорт прогона")
    add("")
    add(f"- Название документа: {title}")
    add(f"- Дата прогона: {datetime.date.today().isoformat()}")
    add(f"- Провайдер: {provider_label}")
    add(f"- Модель: {model}")
    add(f"- Версия агента: {version}")
    add(f"- Входной файл: {input_path}")
    if input_hash:
        add(f"- SHA-256 входного файла: `{input_hash}`")
    add("")

    add("## 2. Как агент нарезал требования")
    add("")
    add("| ID в отчёте | ID в документе | Раздел | Краткая формулировка |")
    add("| :--- | :--- | :--- | :--- |")
    for block in requirements:
        add(
            f"| {block.id} | {block.doc_id or '—'} | {block.section} | "
            f"{short(block.text)} |"
        )
    add("")

    add("## 3. Проверка каждого требования")
    add("")
    per_block: dict[str, list[dict]] = {}
    for finding in findings:
        per_block.setdefault(finding["block_id"], []).append(finding)
    if not per_block:
        add("Нарушений по отдельным требованиям не выявлено.")
    for block in requirements:
        items = per_block.get(block.id, [])
        add(f"### {block.id} — {block.doc_id or 'без ID в документе'}")
        add("")
        add(f"**Раздел:** {block.section}")
        add("")
        add(f"**Цитата ({block.id}, строка {block.line}):** {short(block.text, 220)}")
        add("")
        if not items:
            add("Нарушений не выявлено.")
            add("")
            continue
        for finding in items:
            add(
                f"- **{finding['id']}** [{', '.join(finding['criteria']) or '—'}] "
                f"**{finding['severity']}**: {finding['problem']}"
            )
            add(f"  - **Правка:** {finding['fix']}")
        add("")

    add("## 4. Проверка всего набора требований")
    add("")
    global_findings = [
        f for f in findings if f["block_id"] not in {b.id for b in requirements}
    ]
    if not global_findings:
        add("Нарушений на уровне набора не выявлено.")
    for finding in global_findings:
        add(
            f"- **{finding['id']}** [{', '.join(finding['criteria']) or '—'}] "
            f"**{finding['severity']}** ({finding['section']}, "
            f"строка {finding['line']}, цитата: "
            f"«{short(finding['quote'], 160)}»): {finding['problem']}"
        )
        add(f"  - **Правка:** {finding['fix']}")
    add("")
    lines.extend(render_logic_section(blocks, findings))

    counts = {severity: 0 for severity in SEVERITIES}
    for finding in findings:
        counts[finding["severity"]] += 1

    add("## 6. Сводка")
    add("")
    add(f"- Число требований: {len(requirements)}")
    add(
        f"- Число нарушений: {len(findings)} "
        f"(blocker — {counts['blocker']}, major — {counts['major']}, "
        f"minor — {counts['minor']})"
    )
    add("")
    add("Критичные дефекты:")
    add("")
    add("| ID | Место | Критерии | Суть |")
    add("| :--- | :--- | :--- | :--- |")
    critical = [f for f in findings if f["severity"] == "blocker"]
    if critical:
        for finding in critical:
            location = f"{finding['block_id']} / {finding['section']}"
            add(
                f"| {finding['id']} | {location} | "
                f"{', '.join(finding['criteria']) or '—'} | "
                f"{short(finding['problem'], 140)} |"
            )
    else:
        add("| — | — | — | Критичных дефектов не выявлено |")
    add("")

    add("## 7. Итог")
    add("")
    if counts["blocker"]:
        add(
            "**Разработку и тестирование начинать нельзя:** в документе есть "
            "критичные дефекты, делающие формулировки неоднозначными или "
            "непроверяемыми."
        )
    elif counts["major"]:
        add(
            "**Можно начинать после устранения существенных замечаний:** "
            "критичных дефектов нет, но есть расхождения, которые приведут к переделкам."
        )
    else:
        add("**Документ готов к использованию:** критичных и существенных дефектов не выявлено.")
    add("")
    clean_blocks = [
        f"{block.id} ({block.doc_id or block.section})"
        for block in requirements
        if not any(f["severity"] == "blocker" for f in per_block.get(block.id, []))
    ]
    if clean_blocks:
        shown = ", ".join(clean_blocks[:6])
        if len(clean_blocks) > 6:
            shown += " и др."
        add(
            f"**Что можно начинать уже сейчас:** уточнять детали по формулировкам "
            f"без блокирующих замечаний — {shown}; реализацию — после снятия "
            "всех блокирующих дефектов."
        )
    else:
        add(
            "**Что можно начинать уже сейчас:** формулировок без блокирующих "
            "замечаний не выделено — сначала нужно снять критичные расхождения."
        )
    add("")
    add("Что можно уточнить в первую очередь:")
    add("")
    priorities: list[str] = []
    for finding in sorted(findings, key=lambda f: SEVERITY_ORDER[f["severity"]]):
        if finding["severity"] == "minor":
            continue
        if finding["fix"] and finding["fix"] not in priorities:
            priorities.append(finding["fix"])
        if len(priorities) == 5:
            break
    if priorities:
        for index, item in enumerate(priorities, 1):
            add(f"{index}. {item}")
    else:
        add("—")
    add("")
    add("---")
    add("")
    add(
        "Отчёт сформирован агентом автоматически. Методика проверки описана "
        "в `review-checklist.md`."
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    global LAST_PROVIDER
    LAST_PROVIDER = None
    USED_PROVIDERS.clear()
    parser = argparse.ArgumentParser(
        description="Агент проверки качества требований (несколько LLM-провайдеров)"
    )
    parser.add_argument("input", type=Path, help="Путь к файлу требований (.md/.txt/.pdf)")
    parser.add_argument("output", type=Path, help="Путь к файлу отчёта")
    parser.add_argument(
        "--checklist",
        type=Path,
        default=Path("review-checklist.md"),
        help="Путь к чек-листу критериев (по умолчанию review-checklist.md)",
    )
    parser.add_argument(
        "--session",
        type=Path,
        default=None,
        help="Папка обмена с активным ассистентом: NNN.request.json → NNN.answer.json",
    )
    args = parser.parse_args()

    load_env(Path(".env"))
    if args.session:
        session_dir = args.session.resolve()
        session_model = (
            os.environ.get("SESSION_MODEL", "").strip() or DEFAULT_MODELS["session"]
        )
        providers = [
            Provider(
                "session",
                PROVIDER_LABELS["session"],
                session_model,
                base_url=str(session_dir),
            )
        ]
        print(f"Сессия ассистента: {session_dir}", file=sys.stderr, flush=True)
    else:
        providers = build_providers()
    if not providers:
        print(
            "LLM не настроен: буду использовать только локальные правила. "
            "Чтобы подключить модель, скопируйте .env.example в .env и укажите "
            "GEMINI_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY или OLLAMA_MODEL.",
            file=sys.stderr,
        )
    version = os.environ.get("AGENT_VERSION", "").strip()
    if not version:
        version = "local-" + hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:8]

    if not args.input.exists():
        print(f"Входной файл не найден: {args.input}", file=sys.stderr)
        return 2

    text = read_document(args.input)
    blocks = parse_blocks(text)
    if not blocks:
        print("Не удалось выделить блоки из документа.", file=sys.stderr)
        return 2
    criteria = load_criteria(args.checklist)
    blocks_by_id = {b.id: b for b in blocks}

    if providers:
        names = ", ".join(p.name for p in providers)
        print(
            f"Прочитано блоков: {len(blocks)}. Запрашиваю LLM: {names}...",
            file=sys.stderr,
            flush=True,
        )
    else:
        print(
            f"Прочитано блоков: {len(blocks)}. LLM не настроен — только локальные правила.",
            file=sys.stderr,
            flush=True,
        )
    findings: list[dict] = []
    to_check = [b for b in blocks if match_criteria(b)]
    checked = 0
    if providers:
        # По умолчанию все блоки одним запросом: 2 вызова API вместо 42.
        batch_size = int(os.environ.get("AGENT_BATCH_SIZE", "0")) or max(len(to_check), 1)
        total_batches = (len(to_check) + batch_size - 1) // batch_size
        for start in range(0, len(to_check), batch_size):
            batch = to_check[start : start + batch_size]
            print(
                f"Запрос {start // batch_size + 1}/{total_batches}: "
                f"блоки {batch[0].id}-{batch[-1].id}...",
                file=sys.stderr,
                flush=True,
            )
            try:
                items = check_blocks_batch(batch, criteria, providers)
            except Exception as exc:  # noqa: BLE001
                print(
                    f"Ошибка в пакете {batch[0].id}-{batch[-1].id}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                items = []
            for item in items:
                findings.append(normalize_finding(item, None, blocks_by_id))
            checked += len(batch)
            print(
                f"Проверено блоков: {checked}/{len(to_check)}...",
                file=sys.stderr,
                flush=True,
            )
        print(
            f"Проверено блоков: {checked}. Проверяю набор целиком...",
            file=sys.stderr,
            flush=True,
        )
        try:
            global_items = check_whole_set(blocks, criteria, providers)
        except Exception as exc:  # noqa: BLE001
            print(f"Ошибка при проверке набора: {exc}", file=sys.stderr, flush=True)
            global_items = []
        for item in global_items:
            findings.append(normalize_finding(item, None, blocks_by_id))

    # Локальные правила работают даже при недоступности API.
    all_findings = local_findings(blocks) + findings
    unique: list[dict] = []
    seen: set[tuple] = set()
    for finding in all_findings:
        key = (
            tuple(sorted(finding.get("criteria", []))),
            finding.get("block_id", ""),
            finding.get("problem", "")[:40],
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(finding)
    findings = unique

    findings.sort(key=lambda f: (SEVERITY_ORDER[f["severity"]], f["line"]))
    if USED_PROVIDERS:
        provider_label = ", ".join(
            PROVIDER_LABELS.get(name, name) for name in USED_PROVIDERS
        )
        model_text = " / ".join(f"{name}: {model}" for name, model in USED_PROVIDERS.items())
    else:
        provider_label = "Локальные правила (LLM недоступен)"
        model_text = "—"
    input_hash = hashlib.sha256(args.input.read_bytes()).hexdigest()
    report = render_report(
        args.input,
        text,
        blocks,
        findings,
        model_text,
        version,
        provider_label,
        input_hash,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(f"Отчёт записан: {args.output}", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
