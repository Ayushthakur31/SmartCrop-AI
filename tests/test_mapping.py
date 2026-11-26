"""
Unit tests for crop name mapping and text normalization.
"""

from src.data.crop_mapping import normalize_crop_name, normalize_string


def test_normalize_string():
    assert normalize_string("  Rice  ") == "rice"
    assert normalize_string("Cotton  (lint)") == "cotton (lint)"
    assert normalize_string("Moong  (Green Gram) ") == "moong (green gram)"


def test_crop_mapping_explicit_cases():
    test_cases = {
        "mungbean": "Moong(Green Gram)",
        "pigeonpeas": "Arhar/Tur",
        "blackgram": "Urad",
        "mothbeans": "Moth",
        "lentil": "Masoor",
        "chickpea": "Gram",
        "cotton": "Cotton(lint)",
        "rice": "Rice",
        "maize": "Maize",
        "banana": "Banana",
        "coconut": "Coconut",
        "jute": "Jute",
    }
    for input_crop, expected_output in test_cases.items():
        assert normalize_crop_name(input_crop) == expected_output


def test_crop_mapping_whitespace_case_variations():
    assert normalize_crop_name("  rice ") == "Rice"
    assert normalize_crop_name("Coconut ") == "Coconut"
    assert normalize_crop_name("MUNGbean") == "Moong(Green Gram)"
    assert normalize_crop_name("   CHICKPEA  ") == "Gram"
