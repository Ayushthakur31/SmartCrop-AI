"""
Crop Name Mapping Module for SmartCrop AI.

Standardizes crop names across datasets (Crop Recommendation vs Crop Yield)
using a canonical crop naming dictionary and text normalization.
"""

import logging
import re
from typing import Dict, Optional

logger = logging.getLogger(__name__)

# Canonical mapping from normalized recommendation names to canonical yield dataset crop names
CROP_MAPPING: Dict[str, str] = {
    "rice": "Rice",
    "maize": "Maize",
    "banana": "Banana",
    "coconut": "Coconut",
    "cotton": "Cotton(lint)",
    "jute": "Jute",
    "mungbean": "Moong(Green Gram)",
    "pigeonpeas": "Arhar/Tur",
    "blackgram": "Urad",
    "mothbeans": "Moth",
    "lentil": "Masoor",
    "chickpea": "Gram",
}


def normalize_string(text: str) -> str:
    """
    Normalize string by lowercasing, stripping whitespace, removing unnecessary multiple spaces,
    and removing trailing punctuation.
    """
    if not isinstance(text, str):
        return ""
    cleaned = text.lower().strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def normalize_crop_name(crop_name: str) -> str:
    """
    Normalize raw crop name string and return mapped canonical crop name if available.
    
    Examples:
    "rice" -> "Rice"
    "Rice" -> "Rice"
    "coconut" -> "Coconut"
    "Coconut " -> "Coconut"
    "mungbean" -> "Moong(Green Gram)"
    "pigeonpeas" -> "Arhar/Tur"
    "blackgram" -> "Urad"
    "mothbeans" -> "Moth"
    "lentil" -> "Masoor"
    "chickpea" -> "Gram"
    "cotton" -> "Cotton(lint)"
    """
    if not crop_name or not isinstance(crop_name, str):
        return ""

    raw_cleaned = crop_name.strip()
    normalized_key = normalize_string(raw_cleaned)

    # 1. Direct key match in explicit mapping dictionary
    if normalized_key in CROP_MAPPING:
        return CROP_MAPPING[normalized_key]

    # 2. Check if normalized_key matches any mapped canonical target (case-insensitive)
    for canonical_target in CROP_MAPPING.values():
        if normalize_string(canonical_target) == normalized_key:
            return canonical_target

    # 3. Log unmapped crop name (debug level)
    logger.debug("Unmapped or excluded crop name encountered: '%s'", crop_name)
    return raw_cleaned
