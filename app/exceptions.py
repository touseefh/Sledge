"""Domain-specific exception hierarchy for the extraction pipeline."""


class ExtractionPipelineError(Exception):
    """Base exception for all pipeline errors."""


class ConfigurationError(ExtractionPipelineError):
    """Raised when required configuration or credentials are missing or invalid."""


class DocumentError(ExtractionPipelineError):
    """Raised when an input document cannot be read or validated."""


class UnsupportedFileTypeError(DocumentError):
    """Raised when the input file extension is not supported."""


class EmptyDocumentError(DocumentError):
    """Raised when a document contains no text to process."""


class ScannedPDFError(DocumentError):
    """Raised when a PDF contains pages but no extractable text (OCR required)."""


class LLMClientError(ExtractionPipelineError):
    """Raised when communication with the LLM provider fails."""


class LLMAuthenticationError(LLMClientError):
    """Raised when the LLM provider rejects credentials."""


class LLMRateLimitError(LLMClientError):
    """Raised when the LLM provider rate-limits the request after retries."""


class LLMTimeoutError(LLMClientError):
    """Raised when the LLM request times out after retries."""


class LLMResponseError(ExtractionPipelineError):
    """Raised when the LLM returns an empty, malformed, or unparseable response."""
