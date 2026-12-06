# Lesson 10: stores

**What you learn:** a *store* holds the index. This lesson writes to a Ladybug Flight server safely: a write is a `transaction`, a list of statements the server runs once, in order, with bound parameters (no escaping), and rolls back entirely if any fails. A plain query is read-only.

**Needs:** `pip install pyarrow`, and the Ladybug Flight server binary (set `LADYBUG_FLIGHT_SERVER`, or build it as the README says).

## Files

| file | lines | what it does |
|---|---|---|
| `run_db.sh` | 1 | starts a **scratch** server on port 50061 with a throwaway database. Never point the lesson at your real index. |
| `hello_write.py` | 83 | sends transactions: bound parameters, a rollback on failure, a revision check, plain read-only queries, and finally the LadyGraph way: save a concept with its evidence and read it back. |

## Run it

```bash
bash tutorial/10_stores/run_db.sh                     # terminal 1: the scratch server
PYTHONPATH=. python tutorial/10_stores/hello_write.py   # terminal 2
```

## Good to know

- The last step uses LadyGraph itself, so it needs the package on the path (`PYTHONPATH=.`).
