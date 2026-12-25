"""Keyword groups from the design. Match is a case-insensitive substring."""

from app.models import Category, KeywordMatch, KeywordRule

KEYWORD_RULES: list[KeywordRule] = [
    KeywordRule(
        category=Category.critical,
        phrases=[
            "production is completely down",
            "security breach",
            "data loss",
        ],
    ),
    KeywordRule(
        category=Category.billing,
        phrases=["refund", "billed", "invoice"],
    ),
    KeywordRule(
        category=Category.technical,
        phrases=["webhook", "sso", "saml", "two-factor"],
    ),
    KeywordRule(
        category=Category.general,
        phrases=["password", "add more users", "cancel"],
    ),
]

ACCOUNT_PHRASES = ("add more users", "cancel")
HIGH_COMPLEXITY_PHRASES = ("sso", "saml", "two-factor")


class KeywordBook:
    """Mutable keyword list. Feedback appends a phrase after it is corrected three times."""

    def __init__(self) -> None:
        self.rules = [rule.model_copy(deep=True) for rule in KEYWORD_RULES]
        self.account_phrases = list(ACCOUNT_PHRASES)

    def match(self, subject: str) -> KeywordMatch:
        lowered = subject.lower()
        matched: list[Category] = []
        for rule in self.rules:
            if any(phrase in lowered for phrase in rule.phrases):
                matched.append(rule.category)

        if Category.critical in matched:
            return KeywordMatch(
                category=Category.critical,
                confidence=1.0,
                matched_groups=matched,
            )

        non_critical = [category for category in matched if category is not Category.critical]
        if len(non_critical) == 1:
            return KeywordMatch(
                category=non_critical[0],
                confidence=1.0,
                matched_groups=non_critical,
            )
        if len(non_critical) >= 2:
            return KeywordMatch(
                category=None,
                confidence=0.5,
                matched_groups=non_critical,
            )
        return KeywordMatch(category=None, confidence=0.0, matched_groups=[])

    def belongs_on_account(self, subject: str) -> bool:
        lowered = subject.lower()
        return any(phrase in lowered for phrase in self.account_phrases)

    def add_phrase(self, category: Category, phrase: str) -> None:
        cleaned = phrase.strip().lower()
        if not cleaned:
            return
        for rule in self.rules:
            if rule.category is category and cleaned not in rule.phrases:
                rule.phrases.append(cleaned)
                return

    def add_account_phrase(self, phrase: str) -> None:
        cleaned = phrase.strip().lower()
        if cleaned and cleaned not in self.account_phrases:
            self.account_phrases.append(cleaned)


def match_keywords(subject: str) -> KeywordMatch:
    return KeywordBook().match(subject)


def belongs_on_account(subject: str) -> bool:
    return KeywordBook().belongs_on_account(subject)
