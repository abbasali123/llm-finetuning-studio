class StudioError(Exception):
    """Base class for domain errors (mapped to HTTP codes by the API)."""


class ValidationError(StudioError):
    pass


class NotFoundError(StudioError):
    pass


class ConflictError(StudioError):
    pass


class TrainingError(StudioError):
    """A training job failed or its configuration cannot be satisfied."""
