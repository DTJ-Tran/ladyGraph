from ladygraph.llm.adk import AdkLlmClient, LlmConfig, build_model
from ladygraph.core.concept import Found
from datetime import datetime
from pathlib import Path
import yaml
from ladygraph.core.validity import DEFAULT_TZ
from ladygraph.sources.sql import SqlSource, SqlSourceConfig
import requests
import asyncio
from ladygraph.llm import LlmError
from envcheck import require_env

api_base = require_env("GEMMA_URL", "the base URL of your Gemma endpoint")
llm_config = LlmConfig(
    backend="litellm",
    model="google/gemma-4-E4B-it",
    api_base=api_base+"/v1", 
    temperature=0.3,
    max_output_tokens=8129,

)

model = build_model(llm_config)

adk_client = AdkLlmClient(model,llm_config)

requests.get(url=api_base+"/health",timeout=200) # make a warm-up call


SYSTEM = """You index Vietnamese bank policy text. Read the passage and list the concepts it states.

  A concept is something a staff member could search for: a limit, rule, condition, procedure, document, or the unit or role that acts or approves.
  - word: a short noun phrase from the text, in Vietnamese with diacritics. Not an article number, heading or sentence.
  - quote: the shortest span that states the concept, copied exactly. Do not translate or fix it.
  - Skip article numbers ("Điều 5") and anything the passage only mentions without saying something about it.

  Example
  Passage: Điều 9. Mức chi hội thảo tối đa 2 triệu đồng/người, do Phòng Hành chính duyệt.
  Answer: {"candidates": [
   {"word": "mức chi hội thảo", "type": "Rule", "description": "Maximum spend per person at a seminar is 2 million dong.", "quote": "Mức chi hội thảo tối đa 2 triệu đồng/người"},
   {"word": "Phòng Hành chính", "type": "Body", "description": "The department that approves seminar spending.", "quote": "do Phòng Hành chính duyệt"}]}
"""
CONFIG = Path(__file__).with_name("sql_source.yaml")
with open(CONFIG, encoding="utf-8") as f:
    raw = yaml.safe_load(f)                      # {"sources": [ {...}, ... ]}

async def extract_one(sem, doc):
    async with sem:
        text =  "\n\n".join(p.text for p in doc.passages)
        try:
            found = await adk_client.acomplete(SYSTEM, text, Found)
            return doc.address, found.candidates
        except LlmError as exc:
            return doc.address, exc

async def main(docs, limit=8):
    sem = asyncio.Semaphore(limit)
    return await asyncio.gather(*[extract_one(sem, d) for d in docs])


config = SqlSourceConfig.model_validate(raw["sources"][0])   # one entry of `sources`, not the whole file
source = SqlSource(config)

scope = source._run(name="get_scope") # scope == domain : fiance
now = datetime.now(DEFAULT_TZ)
versions = source.manifest("finance", now)
# unit = next(iter(versions)) # 1 files == 1 unit
# get the name of the documents
domain="finance"
names = {u: source.read(domain, u).title for u in versions}
# print(names)

# for file_name in names:
#     doc = source.read(domain, file_name) # the full-text document
#     passages = doc.passages
#     full_text =""
#     full_text += "".join(chunk.text for chunk in passages)
#     result = result = adk_client.complete(
#         system=SYSTEM,
#         prompt=full_text,
#         schema=Found,
#     )
#     # print(doc.address, "|", doc.title)
#     # print(doc.passages)
#     print(result.candidates)
#     print("\n")

docs = [source.read(domain, unit) for unit in versions]  # database reads first, they are fast
results = asyncio.run(main(docs))

for res in results:
    _, concept_list = res
    print(concept_list)
    print("\n")
    
# result = result = adk_client.complete(
#     system=SYSTEM,
#     prompt="Điều 5. Định mức chi phí tiếp khách tối đa là 70% ngân sách đã duyệt.",
#     schema=Found,
# )

# print(result.candidates[0])