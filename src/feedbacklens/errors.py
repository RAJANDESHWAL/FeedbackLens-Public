"""Public, sanitized errors: never include raw feedback values."""


class FeedbackLensError(Exception):
    """An actionable input, configuration, or storage error."""
