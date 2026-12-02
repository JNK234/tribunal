# ABOUTME: Oracle that labels a Response against gold into a ResponseClass.
# ABOUTME: Re-exports the classifier and the answer extractors.
from tribunal.oracle.classify import OracleResult, classify, label_response
from tribunal.oracle.extract import extract_letters, match_freeform, normalize

__all__ = ["OracleResult", "classify", "extract_letters", "label_response", "match_freeform", "normalize"]
