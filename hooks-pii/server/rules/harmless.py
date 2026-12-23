"""Values that a secret rule matches although the text itself shows they are no secret.

Every check needs positive evidence in the text: a name where a value would be, a sentence
about a password, a search result on the line after an empty key. A value in doubt stays a
secret. The checks run on what a rule matched, never on the whole text.
"""

from __future__ import annotations

import re

# What ends a value in code. A bare value in a config file ends its line instead, so it
# never reaches the checks that need this.
CODE_END = r"(?=\s*[,)}\]])"
SECRET_WORD = r"(?:password|passwd|passphrase|token|secret|key|credentials?)"

# An HTTP header's name, as in GATEWAY_HEADER_TOKEN = 'X-GATEWAY-TOKEN'. Letters only, and
# all in capitals or behind the X-, so no generated token has this shape.
HEADER_NAME = re.compile(
    r"(?:[Xx](?:-[A-Za-z]+)+|(?:[A-Z]+-)+(?:TOKEN|KEY|PASSWORD|SECRET))(?![\w-])"
)
# A variable that names a secret, as in login(password=PASSWORD) or {'token': user_token}.
VARIABLE = re.compile(
    rf"(?:[A-Z]+(?:_[A-Z]+)*_)?{SECRET_WORD.upper()}{CODE_END}"
    rf"|(?:[a-z]+_)+{SECRET_WORD}{CODE_END}"
)
# A setting looked up by its name. A number may be part of the name: APP1234_PASSWORD.
SETTING_NAME = r"[\"'][A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*_(?:PASSWORD|TOKEN|SECRET|KEY)[\"']"
LOOKUP = re.compile(
    rf"[A-Za-z_][\w.]*(?:\({SETTING_NAME}"
    # os.environ['DB_PASSWORD']. A quoted fallback behind it, as in ... or 'value', may be
    # a real secret, so that line still warns.
    rf"|\[{SETTING_NAME}\](?!\s*(?:or\b|\|\||\?\?)\s*[\"'`]))"
)
# A type or a constructor of two or more words, as in NEXT_TOKEN: AtomicU64 = or
# TOKEN = ContextVar('user_token'. The first argument must be words, because
# SecretStr("...") wraps a real value.
TYPE_NAME = re.compile(
    r"_*(?:[A-Z][a-z]{2,}){2,}(?:<[\w, ]+>|(?=\s=\s)|\([\"'][a-z]+(?:_[a-z]+)+[\"']\s*[,)])"
    r"|Atomic[A-Z]\d+(?=\s=\s)"
)
# A template that builds the value when the code runs: `e2e-${randomBytes(9)}`.
TEMPLATE = re.compile(r"`[\w-]*\$\{")
# A search result, path:line:, on the line after a key that has no value.
SEARCH_RESULT = re.compile(r"[\w@/-]{0,200}(?:\.[\w-]{1,20}){1,4}[:-]\d{1,6}[:-]")
# A sentence about a password: "the password is shown to staff". A closed list of words
# that describe one, each followed by more of the sentence or by its end.
SENTENCE = re.compile(
    r"(?:shown|hidden|masked|stored|saved|valid|invalid|expired|expiring|wrong|correct"
    r"|incorrect|missing|required|optional|within|near|past|due|close|current|stale|rejected|accepted|unchanged"
    r"|encrypted|hashed|empty|never|always|still|already|only|also|about|used|sent|read"
    r"|checked|rotated|revoked|generated)(?=[.,;:]?(?:\s|$))"
)
BEFORE_SENTENCE = re.compile(r"(?i)(?:password|passphrase|token|secret|key)\s+is\s+$")
# Slack puts digits in every token, and a token is far longer, so xoxb-test is a stand-in.
SLACK_STAND_IN = re.compile(r"xox[a-z]-[A-Za-z-]{0,20}(?![\w-])")
LOOK_BACK = 40
HASH_LOOK_BACK = 140


def is_harmless(text: str, start: int) -> bool:
    """The value a secret rule found at start is a name, code or prose."""
    if HEADER_NAME.match(text, start) or SLACK_STAND_IN.match(text, start):
        return True
    before = text[max(0, start - LOOK_BACK) : start]
    # A rule may take the opening quote as part of the value or leave it out.
    if TEMPLATE.match(text, start - 1 if before.endswith("`") else start):
        return True
    if before.endswith("\n"):
        return SEARCH_RESULT.match(text, start) is not None
    if BEFORE_SENTENCE.search(before):
        return SENTENCE.match(text, start) is not None
    if before.endswith(('"', "'", "`")):
        return False
    return any(check.match(text, start) for check in (VARIABLE, LOOKUP, TYPE_NAME))


# The start of a hash that no key or quote introduces, as in a list of commits.
LONE_HASH = re.compile(r"(?:\A|[^\w=:\"'` ]|[^\s=:\"'`] )[0-9a-f]+$")

# An AWS account id is an address, not a bank account.
AWS_ACCOUNT = re.compile(r"(?i)\baws account(?: id)?\W{1,4}$")


def is_aws_account(text: str, start: int) -> bool:
    return AWS_ACCOUNT.search(text[max(0, start - LOOK_BACK) : start]) is not None


# A clock reading or a hash that passes the card check by chance.
CLOCK_NAME = re.compile(r"(?i)(?:ticks|timestamp|epoch|_ms|_us|_ns)[\"']?\s*[=:]\s*$")


def is_no_card(text: str, start: int, end: int) -> bool:
    """A clock's reading, or digits inside a hash. A hash after "=" or ":" may be a key."""
    # One character more than the longest hash, so a cut never reads as the text's start.
    before = text[max(0, start - HASH_LOOK_BACK) : start]
    if CLOCK_NAME.search(before):
        return True
    if not (before[-1:].isalpha() and text[end : end + 1].isalpha()):
        return False
    lone = LONE_HASH.search(before)
    return lone is not None and len(lone.group()) < HASH_LOOK_BACK
