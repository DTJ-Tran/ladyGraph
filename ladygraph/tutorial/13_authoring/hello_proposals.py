"""Hello world: make what an agent wrote safe to use.

    PYTHONPATH=. python tutorial/13_authoring/hello_proposals.py

The terms are Vietnamese (the source language of the documents) and `en:` is the English rendering the agent proposes.
An agent writes YAML with slips (an unquoted colon), may claim more confidence than it earned, and may add terms nobody asked for.
Code repairs the YAML, drops the extras, and caps `high` confidence unless a search was logged or the documents spell the term out.
"""
from ladygraph.authoring.proposals import cap_confidence, parse_proposals, repair_yaml, to_glossary_yaml

AGENT_FILE = """terms:
  KPI:
    en: key performance indicator
    kind: public
    source: web search: standard term
    confidence: high
  KHKD:
    en: business plan
    kind: internal
    source: documents
    confidence: high
  Hội Đồng Rủi Ro:
    en: Risk Board
    kind: internal
    source: own knowledge
    confidence: high
  QZX:
    en: null
    confidence: low
  Bóng Ma:
    en: ghost
"""
ASKED = ["KPI", "KHKD", "Hội Đồng Rủi Ro", "QZX"]           # the candidates the agent was given
TEXTS = ["Mỗi Kế hoạch kinh doanh (KHKD) do Phòng Kế Toán phê duyệt."]
SEARCHES = ["kpi"]                                          # what the guarded search tool logged

fixed, needed = repair_yaml(AGENT_FILE)
print(f"1. Repaired YAML: {needed} value(s) had an unquoted colon that plain YAML cannot read.")

props, stats = parse_proposals(AGENT_FILE, ASKED)
print(f"2. Parsed {len(props)} proposals; dropped {stats['dropped_not_asked']} term nobody asked about (Bóng Ma).")
print("   claimed:", {t: p.confidence for t, p in props.items()})

capped = cap_confidence(props, SEARCHES, TEXTS)
print(f"\n3. Confidence capped on {capped} term(s): `high` needs a logged search or an expansion in the documents.")
print("   now:    ", {t: p.confidence for t, p in props.items()})
print("   KPI keeps high (a search for it was logged), KHKD keeps high (the text spells it out: 'Kế hoạch kinh doanh (KHKD)'),")
print("   Hội Đồng Rủi Ro drops to medium,")
print("   and QZX, with no English at all, is low.")

text, unresolved = to_glossary_yaml(props, "example")
print("\n4. The glossary text. Every entry is `status: proposed`; terms with no English are left for a person:")
print("   " + "\n   ".join(text.splitlines()[:9]))
print("   ...\n   unresolved:", unresolved)
print("   (`vi` is the key's historical name: it lists the source-language forms of the term, whatever the language.)")
