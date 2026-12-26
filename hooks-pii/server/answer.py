"""The answer check.sh prints, computed in the server instead of in jq.

The hook script used to extract the text, call the detector, and build its output
with about fifteen jq processes per call. Each process costs about 3 ms, which made
the shell the slowest part of a hook. POST /hook gets the raw hook payload and the
caller's policy, and returns the exact stdout and stderr the script used to print.

Everything here copies the script's behaviour, including its order: an unparsable
payload, an empty text, PII_LEVEL=off and the pii:off prefix are all settled before
the detector runs. Failures come back as a status for the script to report, so the
failure messages and the skip log stay in one place, the script.

Standard library only: rules mode runs the server on the system python3.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

CRITICAL = ("secret", "account_number")
MODERATE = ("private_email", "private_phone", "private_address", "private_username")
LOW = ("private_person", "private_url", "private_date")
TIERS = {
    **{label: "critical" for label in CRITICAL},
    **{label: "moderate" for label in MODERATE},
    **{label: "low" for label in LOW},
}
LEVELS = {
    "strict": CRITICAL + MODERATE + LOW,
    "standard": CRITICAL + MODERATE,
    "relaxed": CRITICAL,
}
HINTS = {
    "critical": "Only PII_LEVEL=off would allow this.",
    "moderate": "Drop to PII_LEVEL=relaxed to allow moderate categories (emails/phones/addresses).",
    "low": "Drop to PII_LEVEL=standard to allow low categories (names/urls/dates).",
}
# Separates stdout from stderr in a /hook answer. Neither ever holds it: the script
# reads both from jq, which escapes every control character in JSON, and a masked
# value keeps at most four characters of a span.
SEPARATOR = "\x1e"


def code_version(script: Path) -> str:
    """A hash of the server code: every .py file in the script's folder and below.

    The files go in the byte order of their path relative to that folder. A running
    server keeps the code it started with. check.sh hashes the installed files the
    same way, and a different hash means the server started before those files
    changed.
    """
    folder = script.parent
    digest = hashlib.sha256()
    for module in sorted(
        folder.rglob("*.py"), key=lambda path: path.relative_to(folder).as_posix()
    ):
        digest.update(module.read_bytes())
    return digest.hexdigest()


class HookError(Exception):
    """A request the script must report itself, as an HTTP status."""

    def __init__(self, status: int, detail: str = "") -> None:
        super().__init__(detail)
        self.status, self.detail = status, detail


@dataclass(frozen=True)
class Policy:
    """The caller's settings, which can differ per agent while the server is shared."""

    mode: str
    level: str
    allow_labels: str
    action_mode: str
    allow_bypass: str
    server_mode: str

    @classmethod
    def from_headers(cls, headers: Any, serving_mode: str) -> Policy:
        """The policy check.sh sends in X-Pii-* headers. A missing one takes the default."""
        return cls(
            mode=headers.get("X-Pii-Mode", "auto"),
            level=headers.get("X-Pii-Level", "standard"),
            allow_labels=headers.get("X-Pii-Allow-Labels", ""),
            action_mode=headers.get("X-Pii-Action-Mode", "warn"),
            allow_bypass=headers.get("X-Pii-Allow-Bypass", "1"),
            server_mode=headers.get("X-Pii-Server-Mode", serving_mode),
        )


def answer(
    payload: bytes,
    policy: Policy,
    serving_mode: str,
    scan_max: int,
    detect: Callable[[str], tuple[list[dict], int]],
    rules_only: Callable[[str], list[dict]] | None = None,
) -> str:
    """The script's stdout and stderr for one payload, each closed by SEPARATOR."""
    stdout, stderr = outputs(
        payload, policy, serving_mode, scan_max, detect, rules_only
    )
    return stdout + SEPARATOR + stderr + SEPARATOR


def outputs(
    payload: bytes,
    policy: Policy,
    serving_mode: str,
    scan_max: int,
    detect: Callable[[str], tuple[list[dict], int]],
    rules_only: Callable[[str], list[dict]] | None = None,
) -> tuple[str, str]:
    document = parse(payload)
    text = hook_text(document, policy.mode)
    if not text or policy.level == "off":
        return "", ""
    emit_mode = event_mode(document, policy.mode)
    if (
        policy.allow_bypass == "1"
        and emit_mode == "prompt"
        and text.startswith("pii:off")
    ):
        return "", ""
    if serving_mode != policy.server_mode:
        raise HookError(409, serving_mode)
    # The model is the whole cost of a scan, about 9 ms per KB on an M1 Pro, and the
    # hook waits 5 s for the answer. So the honest limit is a size the model can finish
    # inside that budget. Past it, the deep scan cannot run at all.
    if len(text) > scan_max:
        refused = refused_note(len(text), scan_max)
        if rules_only is None:
            raise HookError(413)
        # The rules cost about 0.04 s per MB, so they cover a text of any size. They
        # are also the layer that carries secrets and card numbers, which is what a
        # large dump of logs or code is most likely to leak.
        started_at = time.perf_counter()
        spans = rules_only(text)
        if not well_formed(spans):
            raise HookError(502)
        # A block needs the whole text, so a block cannot rest on a partial scan. What
        # the rules did find is still a reason to block, and it is the better reason.
        if policy.action_mode == "block" and not selects(policy, spans):
            raise HookError(413)
        return render(
            spans,
            round((time.perf_counter() - started_at) * 1000),
            policy,
            emit_mode,
            refused,
        )
    spans, processing_ms = detect(text)
    if not well_formed(spans):
        raise HookError(502)
    return render(spans, processing_ms, policy, emit_mode)


def well_formed(spans: Any) -> bool:
    """A list of objects with a string label, the shape the script used to insist on."""
    return isinstance(spans, list) and all(
        isinstance(span, dict) and isinstance(span.get("label"), str) for span in spans
    )


def parse(payload: bytes) -> Any:
    """The payload as jq reads it. Blank input is null, as jq then runs no filter."""
    decoded = payload.decode("utf-8", "replace")
    if not decoded.strip():
        return None
    try:
        return json.loads(decoded)
    except ValueError as error:
        raise HookError(422) from error


def hook_text(document: Any, mode: str) -> str:
    """The text the script extracted, after bash dropped NULs and trailing newlines."""
    document = readable(document)
    if mode == "prompt":
        text = prompt_text(document)
    elif mode in ("claude-pretool", "codex-pretool"):
        text = leaf_strings(document, "tool_input")
    elif mode in ("claude-posttool", "codex-posttool"):
        text = leaf_strings(document, "tool_response")
    elif isinstance(document, dict) and "prompt" in document:
        text = prompt_text(document)
    elif isinstance(document, dict) and "tool_response" in document:
        text = leaf_strings(document, "tool_response")
    else:
        text = leaf_strings(document, "tool_input")
    return text.replace("\0", "").rstrip("\n")


# Fields that hold no text a person wrote, as (tool name, field names, value).
OPAQUE_FIELDS = (
    # Codex hands one agent's message to another as Fernet ciphertext that only the
    # OpenAI API can read. The tool name may carry the namespace in front, as in
    # "collaborationsend_message".
    (
        re.compile(r"(spawn_agent|send_message|followup_task)\Z"),
        ("message",),
        re.compile(r"gAAAAA[A-Za-z0-9_-]+=*\Z"),
    ),
    # Claude Code names its own background tasks with a short random id, which the
    # model reads as a secret.
    (
        re.compile(r"\A(Bash|TaskStop|TaskOutput|Monitor|Workflow)\Z"),
        ("backgroundTaskId", "taskId", "task_id"),
        re.compile(r"[a-z0-9]{9,17}\Z"),
    ),
    # A Codex agent names the agents it starts, and addresses them by name or path,
    # as in /root/task1/task_3. The model reads the name as a username. Codex allows
    # only lowercase letters, digits and "_" in a name.
    (
        re.compile(r"(spawn_agent|send_message|followup_task|wait_agent)\Z"),
        ("task_name", "target"),
        re.compile(r"/?[a-z0-9_]+(/[a-z0-9_]+)*\Z"),
    ),
)


# An image as base64, by the first bytes of a PNG, JPEG, GIF or WebP file. The whole
# value has to be base64, so text added to an image is still scanned.
IMAGE_DATA = re.compile(r"(iVBORw0KGgo|/9j/|R0lGOD|UklGR)[A-Za-z0-9+/]*={0,2}\Z")


def without_image(response: Any) -> Any:
    """A Read response without the pixels of the image file it returned.

    Claude Code returns an image as {"type": "image", "file": {"base64": ...}}. The
    detector finds nothing in pixels, and one screenshot is about 200,000 characters: it
    held the scan slot for 2 to 5 s, so the calls behind it were refused unscanned.
    """
    if not isinstance(response, dict) or response.get("type") != "image":
        return response
    file = response.get("file")
    data = file.get("base64") if isinstance(file, dict) else None
    if not isinstance(data, str) or IMAGE_DATA.match(data) is None:
        return response
    return {
        **response,
        "file": {key: item for key, item in file.items() if key != "base64"},
    }


def readable(document: Any) -> Any:
    """The payload without the opaque fields of its tool or the pixels of an image."""
    if not isinstance(document, dict) or not isinstance(document.get("tool_name"), str):
        return document
    kept = dict(document)
    if document["tool_name"] == "Read" and "tool_response" in kept:
        kept["tool_response"] = without_image(kept["tool_response"])
    for tool, names, value in OPAQUE_FIELDS:
        if not tool.search(document["tool_name"]):
            continue
        for part in ("tool_input", "tool_response"):
            if isinstance(kept.get(part), dict):
                kept[part] = {
                    key: item
                    for key, item in kept[part].items()
                    if not (
                        key in names and isinstance(item, str) and value.match(item)
                    )
                }
    return kept


def field(document: Any, name: str) -> Any:
    """jq's .[name]: null on null, an error on anything but an object."""
    if document is None:
        return None
    if not isinstance(document, dict):
        raise HookError(422)
    return document.get(name)


def prompt_text(document: Any) -> str:
    """jq -r '.prompt // empty'."""
    value = field(document, "prompt")
    if value is None or value is False:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, indent=2)
    return json.dumps(value)


def leaf_strings(document: Any, name: str) -> str:
    """Every string under one field, in jq's `..` order, one per line."""
    value = field(document, name)
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return "\n".join(strings_under(value))
    return ""


def strings_under(value: Any) -> list[str]:
    found: list[str] = []
    pending = [value]
    while pending:
        current = pending.pop()
        if isinstance(current, str):
            found.append(current)
        elif isinstance(current, dict):
            pending.extend(reversed(list(current.values())))
        elif isinstance(current, list):
            pending.extend(reversed(current))
    return found


def event_mode(document: Any, mode: str) -> str:
    """The event contract that words the answer. Auto mode reads it off the payload."""
    if mode != "auto":
        return mode
    if isinstance(document, dict) and "prompt" in document:
        return "prompt"
    if isinstance(document, dict) and "tool_response" in document:
        return "claude-posttool"
    return "claude-pretool"


def jq_json(value: Any) -> str:
    """Compact JSON as jq writes it: UTF-8 as is, and DEL escaped like a control."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).replace(
        "\x7f", "\\u007f"
    )


def mask(span: dict) -> str:
    """The span as the script showed it: two characters each end, or [redacted]."""
    raw = span.get("text")
    shown = (
        ""
        if raw is None or raw is False
        else raw
        if isinstance(raw, str)
        else jq_json(raw)
    )
    shown = re.sub(" +", " ", re.sub("[\r\n\t]+", " ", shown))
    return "[redacted]" if len(shown) < 12 else shown[:2] + "..." + shown[-2:]


def selected_labels(level: str, allow_labels: str) -> tuple[str, ...]:
    labels = LEVELS.get(level, LEVELS["standard"])
    allowed = (
        {label.strip() for label in allow_labels.split(",")} if allow_labels else set()
    )
    return tuple(label for label in labels if label not in allowed)


def selects(policy: Policy, spans: list[dict]) -> bool:
    """True when the policy's level selects at least one of these spans."""
    labels = selected_labels(policy.level, policy.allow_labels)
    return any(span["label"] in labels for span in spans)


def scan_kb(size: int) -> int:
    """A size in KB, rounded up, so the note never understates what was not checked."""
    return (size + 1023) // 1024


def scan_size(size: int) -> str:
    """A size as a person reads it: characters below a kilobyte, whole KB above."""
    return f"{size} characters" if size < 1024 else f"{scan_kb(size)} KB"


def refused_note(size: int, scan_max: int) -> str:
    """Why the deep scan did not run over this text, and what covered it instead."""
    return (
        f"The deep scan did not run: the scan cap is {scan_size(scan_max)} and this "
        f"text is {scan_size(size)}, so names, emails, addresses and dates were not "
        "checked. Only the secret and card rules covered the whole text."
    )


# What the agent reads after a warning. The detector errs toward flagging, so the
# agent is the one that tells a real leak from a false positive.
WARN_GUIDANCE = (
    "The detector often flags values that are not sensitive, such as commit hashes, run or build ids, "
    "version strings, platform names, documented test values and example addresses. Check each detection "
    "against its context. If a detection is not sensitive, ignore this warning and do not mention it. "
    "If a detection is real sensitive data, continue the task, refer to the value only in a redacted form, "
    "and tell the user where it is exposed. For a secret, tell the user to rotate or revoke it. "
    "Keep personal data out of anything the user will share. Do not stop or refuse the task because of this warning."
)


def render(
    spans: list[dict],
    processing_ms: int,
    policy: Policy,
    emit_mode: str,
    refused: str = "",
) -> tuple[str, str]:
    """stdout and stderr for the detector's spans.

    `refused` says the deep scan did not run over the whole text, and names what did
    cover it. Block mode only reaches it holding a rule hit: outputs() refuses a clean
    oversized text rather than ask for a block over a partial scan.
    """
    if not spans and not refused:
        return "", ""
    labels = selected_labels(policy.level, policy.allow_labels)
    marked = [
        (span["label"], TIERS.get(span["label"], "unknown"), mask(span))
        for span in spans
    ]
    selected = [item for item in marked if item[0] in labels]
    stderr = "".join(
        f"PII below level: [{label}({tier})] {masked}\n"
        for label, tier, masked in marked
        if label not in labels
    )
    if not selected and not refused:
        return "", stderr
    listed = ", ".join(
        sorted({f"{label}({tier}): {masked}" for label, tier, masked in selected})
    )
    event, location, subject = WORDING.get(emit_mode, WORDING[""])
    if policy.action_mode == "warn":
        if selected:
            found = f"PII detector warning: possible sensitive data was identified {location}: {listed}. {subject} was allowed because PII_ACTION_MODE=warn."
        else:
            found = f"PII detector warning: no secret or card was found {location}."
        # The cause belongs in the message the human reads: a clean result over part of
        # the text must not read like a clean result over all of it.
        message = f"{found} {refused}".strip()
        stdout = jq_json(
            {
                "continue": True,
                "systemMessage": message,
                "hookSpecificOutput": {
                    "hookEventName": event,
                    "additionalContext": f"{message} {WARN_GUIDANCE}",
                },
            }
        )
        return stdout + "\n", stderr
    stderr += "".join(
        f"PII block: [{label}({tier})] {masked}\n" for label, tier, masked in selected
    )
    stderr += f"pii-check: blocked {len(selected)} span(s) in {processing_ms}ms at level={policy.level}\n"
    reason = (
        f"{block_reason(listed, selected, policy.level, emit_mode)} {refused}".strip()
    )
    return block_response(reason, emit_mode), stderr


# event name, where the data was found, and what was let through, per event contract
WORDING = {
    "prompt": ("UserPromptSubmit", "in the user prompt", "The user prompt"),
    "claude-pretool": ("PreToolUse", "in the tool input", "The tool input"),
    "codex-pretool": ("PreToolUse", "in the tool input", "The tool input"),
    "claude-posttool": ("PostToolUse", "in tool output", "The tool output"),
    "codex-posttool": ("PostToolUse", "in tool output", "The tool output"),
    "": ("UserPromptSubmit", "in the input", "The input"),
}


def block_reason(listed: str, selected: list, level: str, emit_mode: str) -> str:
    tiers = {tier for _, tier, _ in selected}
    highest = next(
        (tier for tier in ("critical", "moderate", "low") if tier in tiers), ""
    )
    hint = HINTS.get(highest, "")
    if emit_mode == "prompt":
        return f"PII in prompt: {listed}. Blocked at PII_LEVEL={level}. {hint}"
    if emit_mode in ("claude-pretool", "codex-pretool"):
        return f"PII in tool input: {listed}. Blocked at PII_LEVEL={level}. {hint} The tool did not run, so the value has not left this machine. The hooks-pii scanner blocked this. Do not get the blocked content another way: not through another command, tool or file, and not from the user. Tell the user what was blocked, and that unblocking it as described here is the way forward. Then finish the parts of the task that do not need the blocked content."
    if emit_mode in ("claude-posttool", "codex-posttool"):
        return f"PII in tool output: {listed}. Blocked at PII_LEVEL={level}. {hint} Treat every flagged value in that output as already exposed: do not repeat it, and do not write it to a file or a message. The hooks-pii scanner blocked this. Do not get the blocked content another way: not through another command, tool or file, and not from the user. Tell the user what was blocked, and that unblocking it as described here is the way forward. Then finish the parts of the task that do not need the blocked content."
    return f"PII detected: {listed}. Blocked at PII_LEVEL={level}. {hint}"


def block_response(reason: str, emit_mode: str) -> str:
    if emit_mode in ("claude-pretool", "codex-pretool"):
        decision = {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": reason,
            }
        }
    else:
        decision = {"decision": "block", "reason": reason}
    return jq_json(decision) + "\n"


def scan_record(payload: bytes, status: int, stamp: str) -> str:
    """One log line for a hook call: when, which event and tool, which call, what status.

    It names the call by the id Claude Code writes into the transcript, so a transcript
    record can be matched to a scan. It never holds hook text. A field the payload lacks
    prints as a dash, and a character outside the id alphabet prints as an underscore, so
    one payload cannot split the line.
    """
    try:
        document = json.loads(payload.decode("utf-8", "replace"))
    except ValueError:
        document = None
    fields = document if isinstance(document, dict) else {}

    def field(name: str) -> str:
        value = fields.get(name)
        if not isinstance(value, str) or not value:
            return "-"
        return re.sub(r"[^A-Za-z0-9_.:-]", "_", value)[:80]

    return (
        f"scan {stamp} event={field('hook_event_name')} tool={field('tool_name')}"
        f" id={field('tool_use_id')} status={status}"
    )
