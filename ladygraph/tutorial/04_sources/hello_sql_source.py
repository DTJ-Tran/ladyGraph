from datetime import datetime
from pathlib import Path
import yaml
from ladygraph.core.validity import DEFAULT_TZ
from ladygraph.sources.sql import SqlSource, SqlSourceConfig

CONFIG = Path(__file__).with_name("sql_source.yaml")

with open(CONFIG, encoding="utf-8") as f:
    raw = yaml.safe_load(f)                      # {"sources": [ {...}, ... ]}

config = SqlSourceConfig.model_validate(raw["sources"][0])   # one entry of `sources`, not the whole file
source = SqlSource(config)

scope = source._run(name="get_scope")

print(scope)
now = datetime.now(DEFAULT_TZ)
versions = source.manifest("finance", now) # search all document with domain_id = 'finance` (in the domain finance)
print(len(versions), "valid units in finance")

unit = next(iter(versions))
doc = source.read("finance", unit)
print(doc.address, "|", doc.title)
print(len(doc.passages), "passages; first section:", doc.passages[0].section[:60])
for passage in doc.passages:
    print(passage)
    print("\n")
    # break
# print("next boundary:", source.next_boundary("finance", now))
