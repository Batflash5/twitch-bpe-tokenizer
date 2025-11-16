from __future__ import annotations
import os

from src.clean import clean_text


def test_clean_idempotent():
    s = "@User Check THIS out!!! https://example.com  \t  \n  wow\u200B"
    c1 = clean_text(s)
    c2 = clean_text(c1)
    assert c1 == c2


def test_placeholders_rules():
    s = "hey @name visit https://example.com now"
    c = clean_text(s)
    assert '<USER>' in c
    assert '<URL>' in c
