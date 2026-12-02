"""
Arabic Meaning Composition Package (Task 18).

Builds composite meaning records for Arabic words:
  Word Meaning = Root Primitive + Pattern Template + Attachments + Sentence Role
"""

from meaning.compose import (
    MeaningComposer,
    WordMeaningRecord,
    RootGlossResolver,
    PatternMeaningResolver,
    AttachmentResolver,
)

__all__ = [
    "MeaningComposer",
    "WordMeaningRecord",
    "RootGlossResolver",
    "PatternMeaningResolver",
    "AttachmentResolver",
]
