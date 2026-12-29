class PromptRegressionError(Exception):
    """Base error with a user-facing message."""


class ConfigError(PromptRegressionError):
    pass


class DatasetError(PromptRegressionError):
    pass


class TemplateError(PromptRegressionError):
    pass


class ProviderError(PromptRegressionError):
    pass


class RecordedMissError(ProviderError):
    pass


class AssertionConfigError(PromptRegressionError):
    pass
