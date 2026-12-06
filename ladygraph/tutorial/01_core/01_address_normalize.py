"""
Lesson 1a: addresses and normalization (core/address.py, core/normalize.py).

DATA CONTEXT: you work with raw strings only, no objects yet.
  - one bucket address of the (imaginary) source PDF, i.e. what a source file is called
  - one raw sentence from Điều 5 with messy spacing, line breaks and "≤" (the kind of text PDF extraction gives you)
You learn how a path becomes an Address and how messy text becomes comparable text and a fingerprint.

Most examples are commented out; uncomment one block at a time.
"""
from ladygraph.core.address import *
from ladygraph.core.normalize import fingerprint, locate, faithful, for_matching, slug

from sample_data import test_address

print(parse_address(test_address))

raw = "Điều 5.  Định mức  chi phí tiếp khách\n tối đa ≤ 70% so với dự toán;  tăng tầng không quá 2 lần."
passage = faithful(raw)
print(repr(passage))
print(for_matching(passage))
span    = "≤ 70"
fp      = fingerprint(span)                     # sha256 hex of already-normalized text
start   = locate(passage, fp, len(span), hint_start=120)   # int, or None if not found
print(locate(passage, fingerprint("tối đa ≤ 70%"), len(span)))
print(start)
print(slug("Định mức chi phí"))   # 'dinh-muc-chi-phi'   (empty input gives 'untitled')
