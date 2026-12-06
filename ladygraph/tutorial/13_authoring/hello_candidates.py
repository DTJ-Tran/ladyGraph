"""Hello world: find the terms a translator is most likely to get wrong, before anyone asks a model about them.

    PYTHONPATH=. python tutorial/13_authoring/hello_candidates.py

The term-list builder does not ask a model about every word. It first finds CANDIDATES with patterns: acronyms ("KPI") and runs of
capitalized words ("Hội Đồng Rủi Ro"). A candidate has to appear in at least `min_count` passages, so one-off words are skipped.

The passages are in the SOURCE language (here Vietnamese), the language of the documents before translation. Nothing here looks at
the target language: the builder finds source terms first, and the agent decides how each one is translated later.
"""
from ladygraph.authoring.candidates import find_candidates
from ladygraph.authoring.config import Candidates

PASSAGES = [
    "Gửi báo cáo KPI cho Hội Đồng Rủi Ro vào mỗi tháng.",
    "Đối chiếu KPI với kế hoạch, rồi báo Hội Đồng Rủi Ro và Phòng Kế Toán.",
    "Mỗi SLA do Phòng Kế Toán phụ trách, và SLA nêu các chỉ tiêu KPI.",
    "Điền mẫu ID 12 một lần. OK để tiếp tục.",
]

print("1. The defaults: acronyms and capitalized runs, seen in at least 2 passages.")
for c in find_candidates(PASSAGES, Candidates()):
    print(f"   {c.term!r:20} in {c.count} passages | first seen: {c.context!r}")

print("\n2. `ignore` drops stamps and form words; `known` drops terms the glossary already has.")
cfg = Candidates(ignore=[r"Toán$"])                   # a made-up rule: never ask about anything ending in "Toán"
found = find_candidates(PASSAGES, cfg, known=["KPI"])
print("   ", [c.term for c in found])

print("\n3. A deployment adds its own patterns. Here: any term that starts with 'Phòng' (a department).")
cfg = Candidates(patterns=[r"\bPhòng \w+(?: \w+)?"], min_count=1)
print("   ", [(c.term, c.count) for c in find_candidates(PASSAGES, cfg)])
