"""Scripts: what the arm does on its own, driven by messages from the software it's linked to.

A script (config/script.yaml) is readable YAML: named routines built from the Jobs tab's steps plus a little
logic, handlers for events the linked software reports, and variables kept between runs (which vial is where).
The linked software talks to a ScriptHost through one transport-free entry, `handle(message)`; how the
messages travel (HTTP now, a watched folder, a socket later) is an adapter in script/link.py.

    name: CCIT swaps
    vars:                                   # starting values; kept in config/script_state.yaml between runs
      stations: {Rack 1: empty, Rack 2: empty}
      swaps: 0
    routines:
      swap:                                 # {"type": "run", "routine": "swap", "params": {...}}
        params: [from, to, color]
        steps:
          - lidat: {at: "{from}", color: "{color}", grip_z: 30, grab: true}
            retry: 1                        # try once more if it fails ...
            on_error:                       # ... then this, with {error} set
              - sweep: {path: bench, color: "{color}", grip_z: 30, grab: true}
          - place_at: {at: "{to}", z: 38, travel_z: 120}
          - set: {"stations.{to}": "{color}", "stations.{from}": empty, swaps: "{swaps + 1}"}
          - emit: swapped
            data: {from: "{from}", to: "{to}"}
    on:                                     # {"type": "event", "name": "test_done", "data": {...}}
      test_done:
        - if: "stations[event.station] != 'empty'"
          then:
            - call: swap
              with: {from: "{event.station}", to: Rack 2, color: grey}
          else:
            - log: "nothing to take from {event.station}"
    on_error:                               # any routine that fails: then this (the arm parks by itself after)
      - emit: failed
        data: {error: "{error}"}

Steps
  Any job step, as on the Jobs tab: `{op: lidat, at: S1, ...}` or the short form `{lidat: {at: S1, ...}}`;
  "home" / "park" / "lift" alone. Values may hold {expressions}.
  job: NAME                    run a saved job
  call: ROUTINE, with: {...}   run a routine with these parameters
  set: {name: value, ...}      variables (dotted names reach into dictionaries: "stations.{to}")
  if: EXPR, then: [...], else: [...]
  repeat: N, steps: [...]      /  for_each: EXPR, as: NAME, steps: [...]
  try: [...], retry: N, catch: [...]
  wait_for: SIGNAL, timeout: S, else: [...]   wait for {"type": "signal", "name": SIGNAL}
  wait: SECONDS
  emit: EVENT, data: {...}     an event for the linked software (it reads them with a "query")
  log: TEXT                    /  fail: TEXT
  check: TARGET, color: any, grip_z: 30, save_as: "stations.{t}"
                               look for a vial at a target (as `lidat`, without grabbing) and don't fail if there's
                               none: `last.found`, `last.color`; save_as stores the lid's colour, or "empty"
  Every step may carry `retry: N` and `on_error: [...]`.

Target lists (`targets: {racks: [Rack 1, Rack 2, C3]}`) are named lists of targets to go through:
  for_each: racks, as: t, steps: [{check: "{t}", ...}]    (also as `targets.racks`)

Expressions are Python-like but limited to names, numbers, strings, lists / dicts, indexing, + - * / %,
comparisons, and / or / not, `in`, and len / min / max / int / float / str / round. Names: the script's variables, `params`'s entries (also by bare
name), `event` (name + data), `last` (the previous step's result: ok, op, position, lid_xy), `error`.
"""

import ast
import io
import keyword
import operator
import threading
import time
import tokenize
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from ccit_uarm import config
from ccit_uarm.jobs import OPS, clean, describe, load_jobs

SCRIPT_FILE = config.REPO_ROOT / "config" / "script.yaml"
STATE_FILE = config.REPO_ROOT / "config" / "script_state.yaml"
CONTROL = ("job", "call", "set", "if", "repeat", "for_each", "try", "wait_for", "wait", "emit", "log", "fail", "check")
MODIFIERS = ("retry", "on_error", "note")


class ScriptError(ValueError):
    """A script that's wrong, or a `fail` step."""


# ----------------------------------------------------------------- expressions
_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv}
_CMP = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt,
        ast.GtE: operator.ge, ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b}


class _Dot(dict):
    """A dict whose keys also read as attributes (event.station)."""
    __getattr__ = dict.get


def _wrap(v):
    if isinstance(v, dict) and not isinstance(v, _Dot):
        return _Dot({k: _wrap(x) for k, x in v.items()})
    if isinstance(v, list):
        return [_wrap(x) for x in v]
    return v


_KEEP = {"and", "or", "not", "in", "is", "if", "else", "True", "False", "None", "lambda"}


def _unkeyword(expr: str, names: dict) -> tuple[str, dict]:
    """Let names that are Python keywords (a routine's `from` parameter) be used: they're renamed for parsing."""
    if not any(k in names for k in keyword.kwlist if k not in _KEEP):
        return expr, names
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(expr).readline))
    except (tokenize.TokenError, IndentationError):
        return expr, names
    names = dict(names)
    out = []
    for t in toks:
        if t.type == tokenize.NAME and keyword.iskeyword(t.string) and t.string not in _KEEP and t.string in names:
            names["_kw_" + t.string] = names[t.string]
            t = t._replace(string="_kw_" + t.string)
        out.append((t.type, t.string))
    return tokenize.untokenize(out).strip(), names


_FUNCS = {"len": len, "min": min, "max": max, "int": int, "float": float, "str": str, "round": round}


def evaluate(expr: str, names: dict):
    """A limited expression (see the module's docstring): no calls but _FUNCS', no imports, no attributes but
    data's."""
    expr, names = _unkeyword(str(expr).strip(), names)
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise ScriptError(f"can't read the expression {expr!r}: {e.msg}") from None

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, ast.Name):
            if n.id in ("true", "True"):
                return True
            if n.id in ("false", "False"):
                return False
            if n.id in ("none", "None", "null"):
                return None
            if n.id not in names:
                raise ScriptError(f"unknown name '{n.id}' in {expr!r}")
            return names[n.id]
        if isinstance(n, ast.Attribute):
            v = ev(n.value)
            if not isinstance(v, dict):
                raise ScriptError(f"'{n.attr}' of something that isn't a dictionary, in {expr!r}")
            return v.get(n.attr)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUNCS and not n.keywords:
            try:
                return _FUNCS[n.func.id](*[ev(a) for a in n.args])
            except (TypeError, ValueError) as e:
                raise ScriptError(f"{n.func.id}(): {e}, in {expr!r}") from None
        if isinstance(n, ast.Subscript):
            v, k = ev(n.value), ev(n.slice)
            try:
                return v[k]
            except (KeyError, IndexError, TypeError):
                raise ScriptError(f"no {k!r} in {expr!r}") from None
        if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
            return _BIN[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd, ast.Not)):
            v = ev(n.operand)
            return -v if isinstance(n.op, ast.USub) else (+v if isinstance(n.op, ast.UAdd) else not v)
        if isinstance(n, ast.BoolOp):
            vals = n.values
            if isinstance(n.op, ast.And):
                out = True
                for x in vals:
                    out = ev(x)
                    if not out:
                        return out
                return out
            out = False
            for x in vals:
                out = ev(x)
                if out:
                    return out
            return out
        if isinstance(n, ast.Compare):
            left = ev(n.left)
            for op, right in zip(n.ops, n.comparators):
                r = ev(right)
                if type(op) not in _CMP or not _CMP[type(op)](left, r):
                    return False
                left = r
            return True
        if isinstance(n, ast.IfExp):
            return ev(n.body) if ev(n.test) else ev(n.orelse)
        if isinstance(n, (ast.List, ast.Tuple)):
            return [ev(x) for x in n.elts]
        if isinstance(n, ast.Dict):
            return {ev(k): ev(v) for k, v in zip(n.keys, n.values)}
        raise ScriptError(f"{type(n).__name__} isn't allowed in a script expression ({expr!r})")

    return ev(tree)


def fill(value, names: dict):
    """{expression}s in strings (inside lists / dicts too). A string that is one whole {expression} becomes the
    expression's value (a number stays a number); otherwise each is put into the text."""
    if isinstance(value, dict):
        return {fill(k, names): fill(v, names) for k, v in value.items()}
    if isinstance(value, list):
        return [fill(v, names) for v in value]
    if not isinstance(value, str) or "{" not in value:
        return value
    s = value.strip()
    if s.startswith("{") and s.endswith("}") and s.count("{") == 1:
        return evaluate(s[1:-1], names)
    out, i = [], 0
    while i < len(value):
        j = value.find("{", i)
        if j < 0:
            out.append(value[i:])
            break
        k = value.find("}", j)
        if k < 0:
            raise ScriptError(f"a '{{' without '}}' in {value!r}")
        out.append(value[i:j])
        v = evaluate(value[j + 1:k], names)
        out.append(f"{v:g}" if isinstance(v, float) else str(v))
        i = k + 1
    return "".join(out)


# ----------------------------------------------------------------- the script file
def _as_step(step):
    """A step as {kind: ..., ...}: "home" -> a job step; {lidat: {...}} -> {op: lidat, ...}."""
    if isinstance(step, str):
        if step in OPS:
            return {"op": step}
        raise ScriptError(f"a step '{step}': only home / park and the like may be written alone")
    if not isinstance(step, dict) or not step:
        raise ScriptError(f"a step must be a mapping, not {step!r}")
    if "op" in step:
        return dict(step)
    keys = [k for k in step if k not in MODIFIERS]
    kind = next((k for k in keys if k in CONTROL), None)
    if kind is None:
        ops = [k for k in keys if k in OPS]
        if len(ops) != 1:
            raise ScriptError(f"a step with {', '.join(map(str, keys)) or 'nothing'}: not a job step or a script step")
        body = step[ops[0]] or {}
        if not isinstance(body, dict):
            raise ScriptError(f"'{ops[0]}' needs its settings as a mapping")
        return {"op": ops[0], **body, **{m: step[m] for m in MODIFIERS if m in step}}
    return dict(step)


def _has_expr(v) -> bool:
    if isinstance(v, dict):
        return any(_has_expr(k) or _has_expr(x) for k, x in v.items())
    if isinstance(v, list):
        return any(_has_expr(x) for x in v)
    return isinstance(v, str) and "{" in v


def check(script: dict, known_targets=None, only: tuple | None = None) -> list[str]:
    """What's wrong with a script, as far as can be told without running it (empty: nothing found).
    `known_targets`: the target names that exist (taught + sheet labels); given, a step naming any other
    target outright is a problem (the usual slip: `check: t` inside a for_each, meant as `{t}`), and so is a for
    each / repeat / try / if with nothing inside. `only` = (kind, name): just that routine ("run") or handler
    ("event"), checked before it runs. Without known_targets (loading the file) those two are left to that."""
    problems = []
    if not isinstance(script, dict):
        return ["the script must be a mapping with routines: / on: / vars:"]
    routines = script.get("routines") or {}
    handlers = script.get("on") or {}
    if not isinstance(routines, dict) or not isinstance(handlers, dict):
        return ["routines: and on: must be mappings of names"]
    jobs = load_jobs()

    known = None if known_targets is None else {str(t).lower() for t in known_targets}

    def target_ok(value, w, loopvars):
        """A step's target written outright must exist; a loop variable's name means `{name}` was meant."""
        if known is None or not isinstance(value, str) or "{" in value or value.lower() in known:
            return
        if value in loopvars:
            problems.append(f"{w}: '{value}' is taken as a target's name; to use each one in the for each, "
                            f"write {{{value}}}")
        else:
            problems.append(f"{w}: there's no target named '{value}'")

    def walk(steps, where, loopvars=()):
        if not isinstance(steps, list):
            problems.append(f"{where}: steps must be a list")
            return
        for i, raw in enumerate(steps):
            w = f"{where} step {i + 1}"
            try:
                st = _as_step(raw)
            except ScriptError as e:
                problems.append(f"{w}: {e}")
                continue
            inner = loopvars
            if "for_each" in st:
                var = st.get("as", "item")
                if not isinstance(var, str) or not var.isidentifier():
                    problems.append(f"{w}: 'as' must be one name of letters, digits and _ (e.g. t), not {var!r}")
                else:
                    inner = (*loopvars, var)
            for sub in ("then", "else", "steps", "try", "catch", "on_error"):
                if sub in st:
                    walk(st[sub] if isinstance(st[sub], list) else [], f"{w} {sub}", inner)
            for k, body in (("for_each", "steps"), ("repeat", "steps"), ("try", "try"), ("if", "then")):
                if known is not None and k in st and isinstance(st.get(body), list) and not st[body]:
                    problems.append(f"{w}: nothing inside this step: add steps with its '+ add a step here'")
            if "check" in st:
                target_ok(st["check"], w, loopvars)
                if known is not None and st.get("save_as") == "empty":
                    problems.append(f"{w}: save_as names the value to write the result into (the lid's colour, "
                                    f"or \"empty\"), e.g. stations.{{t}}; 'empty' would make a value named empty")
            if st.get("op") in ("lidat", "place_at") and "at" in st:
                target_ok(st["at"], w, loopvars)
            if "op" in st:
                if st["op"] not in OPS:
                    problems.append(f"{w}: unknown job step '{st['op']}'")
                elif not _has_expr(st):  # no expressions: the job step can be checked now
                    try:
                        clean({k: v for k, v in st.items() if k not in MODIFIERS})
                    except ValueError as e:
                        problems.append(f"{w}: {e}")
            elif "call" in st and "{" not in str(st["call"]) and st["call"] not in routines:
                problems.append(f"{w}: no routine named '{st['call']}'")
            elif "job" in st and "{" not in str(st["job"]) and st["job"] not in jobs:
                problems.append(f"{w}: no saved job named '{st['job']}'")
            elif "if" in st and "then" not in st:
                problems.append(f"{w}: 'if' needs 'then'")
            elif ("repeat" in st or "for_each" in st) and "steps" not in st:
                problems.append(f"{w}: needs 'steps'")
            for k in ("if", "for_each"):
                if k in st:
                    try:
                        ast.parse(str(st[k]), mode="eval")
                    except SyntaxError:
                        problems.append(f"{w}: can't read the expression {st[k]!r}")

    lists = script.get("targets") or {}
    if not isinstance(lists, dict):
        problems.append("targets: must be a mapping of list names to lists of targets")
    else:
        for name, items in lists.items():
            if not isinstance(items, list) or not all(isinstance(x, (str, int, float)) for x in items):
                problems.append(f"target list '{name}': must be a list of target names")
    if only is not None:
        kind, name = only
        if kind == "run" and isinstance(routines.get(name), dict):
            walk(routines[name].get("steps"), f"routine '{name}'")
        elif kind == "event" and name in handlers:
            walk(handlers[name], f"on '{name}'")
        return problems
    for name, r in routines.items():
        if not isinstance(r, dict) or "steps" not in r:
            problems.append(f"routine '{name}': needs steps:")
            continue
        walk(r["steps"], f"routine '{name}'")
    for name, steps in handlers.items():
        walk(steps, f"on '{name}'")
    if "on_error" in script:
        walk(script["on_error"], "on_error")
    return problems


_NESTED = ("then", "else", "steps", "try", "catch", "on_error")


def normalized(script: dict) -> dict:
    """The script with every step in one shape, for the editor: job steps as {op: ...} (the short form
    {lidat: {...}} expanded), nested step lists likewise."""
    def steps(lst):
        out = []
        for raw in lst or []:
            try:
                st = _as_step(raw)
            except ScriptError:
                st = {"raw": raw}
            for k in _NESTED:
                if k in st and isinstance(st[k], list):
                    st[k] = steps(st[k])
            out.append(st)
        return out
    return {"name": script.get("name", ""), "vars": script.get("vars") or {},
            "targets": {k: [str(x) for x in (v or [])] for k, v in (script.get("targets") or {}).items()},
            "routines": {k: {"params": list((v or {}).get("params") or []), "steps": steps((v or {}).get("steps"))}
                         for k, v in (script.get("routines") or {}).items()},
            "on": {k: steps(v) for k, v in (script.get("on") or {}).items()},
            "on_error": steps(script.get("on_error"))}


def to_yaml(script: dict) -> str:
    """A script as readable YAML: job steps in the short form ({lidat: {...}}, or just `home`), keys in the
    order people read them."""
    def step(st):
        st = dict(st)
        if "raw" in st:
            return st["raw"]
        out = {}
        if "op" in st:
            op = st.pop("op")
            mods = {k: st.pop(k) for k in MODIFIERS if k in st}
            body = {k: v for k, v in st.items() if v is not None and v != ""}
            if not body and not mods and op in ("home", "park", "lift"):
                return op
            out[op] = body
            st = mods
        for k, v in st.items():
            if k in ("else", "catch", "on_error") and v == []:
                continue  # an empty branch says nothing
            out[k] = steps(v) if k in _NESTED and isinstance(v, list) else v
        return out

    def steps(lst):
        return [step(s) for s in lst or []]

    doc = {"name": script.get("name") or "script"}
    if script.get("targets"):
        doc["targets"] = {k: list(v) for k, v in script["targets"].items()}
    if script.get("vars"):
        doc["vars"] = script["vars"]
    doc["routines"] = {k: ({"params": v["params"]} if v.get("params") else {}) | {"steps": steps(v.get("steps"))}
                       for k, v in (script.get("routines") or {}).items()}
    if script.get("on"):
        doc["on"] = {k: steps(v) for k, v in script["on"].items()}
    if script.get("on_error"):
        doc["on_error"] = steps(script["on_error"])
    text = yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, width=110)
    return ("# Script for the linked software (made in the Script tab). Every step is described at the top of\n"
            "# src/ccit_uarm/script/engine.py.\n" + text.replace("\non:\n", '\n"on":\n'))


def load_script(path: Path | None = None) -> dict:
    path = Path(path or SCRIPT_FILE)
    if not path.exists():
        return {"name": "(no script)", "vars": {}, "routines": {}, "on": {}}
    s = yaml.safe_load(path.read_text()) or {}
    if True in s:  # YAML 1.1 reads a bare `on:` key as true
        s["on"] = s.pop(True)
    s.setdefault("vars", {})
    s.setdefault("routines", {})
    s.setdefault("on", {})
    return s


# ----------------------------------------------------------------- running
@dataclass
class Item:
    id: int
    kind: str           # "run" or "event"
    name: str
    data: dict
    t: float = field(default_factory=time.time)


class ScriptNotRun(ScriptError):
    """The routine has problems found before it started: nothing moved, so nothing to clean up."""


class _Stop(Exception):
    pass


class ScriptHost:
    """Runs the script for the linked software: messages in (`handle`), one routine / event at a time through
    the controller's worker (so the UI and a script never move the arm at once), events and status out."""

    def __init__(self, controller, path: Path | None = None, state_path: Path | None = None):
        self.ctl = controller
        self.path = Path(path or SCRIPT_FILE)
        self.state_path = Path(state_path or STATE_FILE)
        self.script = load_script(self.path)
        self.vars = self._load_state()
        self.enabled = False       # off at launch: the linked software (or the user) turns autonomy on
        self.inbox: deque[Item] = deque()
        self.outbox: deque[dict] = deque(maxlen=500)
        self.log: deque[dict] = deque(maxlen=500)
        self.signals: dict[str, threading.Event] = {}
        self.current: Item | None = None
        self.step = ""
        self.last_error = None
        self.done: deque[dict] = deque(maxlen=100)   # finished items: {id, ok, error, t}
        self._ids = 0
        self._lock = threading.Lock()
        self._thread = None

    # ------------------------------------------------------------- state
    def _load_state(self) -> dict:
        v = dict(self.script.get("vars") or {})
        if self.state_path.exists():
            saved = yaml.safe_load(self.state_path.read_text()) or {}
            v.update(saved.get("vars") or {})
        return v

    def _save_state(self) -> None:
        self.state_path.write_text("# Script variables, kept between runs (script/engine.py). Delete to start from the "
                                   "script's vars:.\n" + yaml.safe_dump({"vars": self.vars}, sort_keys=False))

    def _log(self, text: str, kind: str = "info") -> None:
        self.log.append({"t": time.time(), "kind": kind, "text": text})

    def emit(self, event: str, data: dict | None = None) -> None:
        self._ids += 1
        self.outbox.append({"id": self._ids, "t": time.time(), "event": event, "data": data or {}})

    # ------------------------------------------------------------- the one entry for the linked software
    def handle(self, msg: dict) -> dict:
        """One message from the linked software, answered at once (work is queued, not waited for):
        run {routine, params} / event {name, data} / signal {name} / query {what, since} / enable {on} /
        stop / reload / reset_vars (back to the script's starting values)."""
        if not isinstance(msg, dict) or "type" not in msg:
            raise ScriptError('a message needs a "type": run, event, signal, query, enable, stop or reload')
        t = msg["type"]
        if t in ("run", "event"):
            name = str(msg.get("routine" if t == "run" else "name") or "")
            table = self.script["routines"] if t == "run" else self.script["on"]
            if name not in table:
                raise ScriptError(f"the script has no {'routine' if t == 'run' else 'handler for the event'} '{name}'")
            data = msg.get("params" if t == "run" else "data") or {}
            if not isinstance(data, dict):
                raise ScriptError(f"{'params' if t == 'run' else 'data'} must be a mapping")
            with self._lock:
                self._ids += 1
                item = Item(self._ids, t, name, data)
                self.inbox.append(item)
            self._log(f"queued {t} '{name}' (#{item.id})")
            return {"ok": True, "queued": item.id, "position_in_queue": len(self.inbox),
                    "enabled": self.enabled}
        if t == "signal":
            name = str(msg.get("name") or "")
            if not name:
                raise ScriptError("a signal needs a name")
            self.signals.setdefault(name, threading.Event()).set()
            self._log(f"signal '{name}'")
            return {"ok": True}
        if t == "query":
            return {"ok": True, **self.query(str(msg.get("what") or "status"), msg)}
        if t == "enable":
            self.enabled = bool(msg.get("on", True))
            self._log(f"autonomy {'on' if self.enabled else 'off'}")
            return {"ok": True, "enabled": self.enabled}
        if t == "stop":
            with self._lock:
                dropped = len(self.inbox)
                self.inbox.clear()
            if self.current is not None:
                self.ctl.stop_job()
            self._log(f"stop (dropped {dropped} queued)")
            return {"ok": True, "dropped": dropped}
        if t == "reset_vars":
            import copy
            self.vars = copy.deepcopy(self.script.get("vars") or {})
            self._save_state()
            self._log("values reset to the script's starting values")
            return {"ok": True, "vars": self.vars}
        if t == "reload":
            problems = self.reload()
            return {"ok": not problems, "problems": problems}
        raise ScriptError(f"unknown message type '{t}'")

    def query(self, what: str, msg: dict) -> dict:
        if what == "status":
            return self.status()
        if what == "vars":
            return {"vars": self.vars}
        if what == "events":
            since = int(msg.get("since") or 0)
            return {"events": [e for e in self.outbox if e["id"] > since]}
        if what == "log":
            return {"log": list(self.log)[-int(msg.get("last") or 50):]}
        if what == "position":
            snap = self.ctl.snapshot()
            r = self.ctl.r
            return {"connected": snap.get("connected"), "busy": snap.get("busy"),
                    "xyz": None if r is None else [round(float(v), 2) for v in r.get_position()] if not snap.get("busy")
                    else None, "joints": snap.get("measured"), "tool": snap.get("tool"), "claw": snap.get("claw")}
        if what == "script":
            return {"name": self.script.get("name"), "routines": {k: (v or {}).get("params", [])
                                                                  for k, v in self.script["routines"].items()},
                    "events": list(self.script["on"])}
        raise ScriptError(f"unknown query '{what}': status, vars, events, log, position or script")

    def status(self) -> dict:
        return {"enabled": self.enabled, "running": None if self.current is None else
                {"id": self.current.id, "kind": self.current.kind, "name": self.current.name, "step": self.step},
                "queued": [{"id": i.id, "kind": i.kind, "name": i.name} for i in self.inbox],
                "last_error": self.last_error, "done": list(self.done)[-10:], "script": self.script.get("name"),
                "arm_busy": self.ctl.busy_label}

    def reload(self) -> list[str]:
        s = load_script(self.path)
        problems = check(s)
        if not problems:
            self.script = s
            for k, v in (s.get("vars") or {}).items():
                self.vars.setdefault(k, v)
            self._log(f"script '{s.get('name')}' loaded")
        return problems

    # ------------------------------------------------------------- the pump: one item at a time, when idle
    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="script", daemon=True)
            self._thread.start()

    def _loop(self) -> None:
        while True:
            try:
                self.pump()
            except Exception as e:  # noqa: BLE001 (keep the pump alive)
                self._log(f"pump: {type(e).__name__}: {e}", "error")
            time.sleep(0.2)

    def pump(self) -> bool:
        """Start the next queued item if autonomy is on and the arm is free. True if one was started."""
        if not self.enabled or self.current is not None or not self.inbox or self.ctl.r is None:
            return False
        if self.ctl.busy_label is not None:
            return False
        with self._lock:
            item = self.inbox.popleft()
        self.current = item
        self.ctl.job_stop.clear()
        self.ctl.suction_stop.clear()
        self.ctl.find_stop.clear()
        label = f"Script: {item.kind} '{item.name}'"

        def work():
            try:
                self._run_item(item)
                self.done.append({"id": item.id, "name": item.name, "ok": True, "t": time.time()})
                return f"{label}: done."
            except Exception as e:
                msg = str(e) or type(e).__name__
                self.last_error = {"id": item.id, "name": item.name, "error": msg, "t": time.time()}
                self.done.append({"id": item.id, "name": item.name, "ok": False, "error": msg, "t": time.time()})
                self._log(f"#{item.id} {item.name} failed: {msg}", "error")
                self.emit("error", {"id": item.id, "name": item.name, "error": msg})
                if not isinstance(e, ScriptNotRun):
                    self._handle_failure(item, msg)
                raise
            finally:
                self.current, self.step = None, ""

        try:
            self.ctl._start(label, work)
        except Exception:
            self.current = None
            with self._lock:
                self.inbox.appendleft(item)
            return False
        return True

    def _handle_failure(self, item: Item, msg: str) -> None:
        """The script's on_error steps, then park: the arm doesn't stay wherever it stopped."""
        names = self._names({}, item, error=msg)
        try:
            if self.script.get("on_error"):
                self._run_steps(self.script["on_error"], names, "on_error")
        except Exception as e:  # noqa: BLE001
            self._log(f"on_error failed too: {e}", "error")
        try:
            self.ctl.job_work([{"op": "park"}], "Script park")()
        except Exception as e:  # noqa: BLE001
            self._log(f"park after the failure failed: {e}", "error")

    # ------------------------------------------------------------- running steps (in the worker)
    def _names(self, params: dict, item: Item | None, **extra) -> dict:
        lists = {k: list(v or []) for k, v in (self.script.get("targets") or {}).items()}
        names = dict(lists)  # target lists by bare name (for_each: racks) and as targets.racks
        names["targets"] = lists
        names.update(self.vars)
        names.update(params)
        names["vars"] = self.vars
        names["params"] = dict(params)
        if item is not None and item.kind == "event":
            names["event"] = {"name": item.name, **item.data}
        names.setdefault("event", {})
        names.setdefault("last", {})
        names.setdefault("error", None)
        names.update(extra)
        return _wrap(names) | {"vars": self.vars}

    def _run_item(self, item: Item) -> None:
        self._log(f"#{item.id} {item.kind} '{item.name}' started")
        problems = check(self.script, self.ctl._known_targets(), (item.kind, item.name))
        if problems:  # found before the arm moves: no on_error, no park
            raise ScriptNotRun("; ".join(problems[:3]) + (" ..." if len(problems) > 3 else ""))
        if item.kind == "run":
            self._call(item.name, item.data, item)
        else:
            self._run_steps(self.script["on"][item.name], self._names({}, item), f"on {item.name}")
        self._log(f"#{item.id} {item.name} done")

    def _call(self, name: str, params: dict, item: Item | None, depth: int = 0) -> None:
        if depth > 20:
            raise ScriptError("routines call each other more than 20 deep")
        r = self.script["routines"].get(name)
        if r is None:
            raise ScriptError(f"no routine named '{name}'")
        want = list(r.get("params") or [])
        missing = [p for p in want if p not in params]
        if missing:
            raise ScriptError(f"routine '{name}' needs {', '.join(missing)}")
        names = self._names(params, item)
        names["_depth"] = depth
        self._run_steps(r["steps"], names, name)

    def _check_stop(self) -> None:
        if self.ctl.job_stop.is_set():
            raise _Stop("stopped")

    def _run_steps(self, steps, names: dict, where: str) -> None:
        for i, raw in enumerate(steps or []):
            self._check_stop()
            st = _as_step(raw)
            tries = 1 + int(st.get("retry", 0) if "try" not in st else 0)
            for attempt in range(tries):
                try:
                    self._run_step(st, names, f"{where} step {i + 1}")
                    break
                except _Stop:
                    raise
                except Exception as e:  # noqa: BLE001 (a failed step: retry, on_error, or up)
                    if attempt + 1 < tries:
                        self._log(f"{where} step {i + 1} failed ({e}): trying again", "warn")
                        continue
                    if st.get("on_error"):
                        self._log(f"{where} step {i + 1} failed ({e}): its on_error", "warn")
                        names["error"] = str(e)
                        self._run_steps(st["on_error"], names, f"{where} step {i + 1} on_error")
                        break
                    raise

    def _run_step(self, st: dict, names: dict, where: str) -> None:
        if "op" in st:
            body = fill({k: v for k, v in st.items() if k not in MODIFIERS}, names)
            step = clean(body)
            self.step = f"{where}: {describe(step)}"
            self.ctl.status = f"Script: {self.step}..."
            self._log(self.step)
            self.ctl.job_work([step], "Script")()
            r = self.ctl.r
            names["last"] = _wrap({"ok": True, "op": step["op"],
                                   "position": [round(float(v), 2) for v in r.get_position()],
                                   "lid_xy": None if self.ctl.finder is None or self.ctl.finder.last_txy is None
                                   else [round(float(v), 2) for v in self.ctl.finder.last_txy]})
            return
        if "job" in st:
            name = fill(st["job"], names)
            job = load_jobs().get(name)
            if job is None:
                raise ScriptError(f"no saved job named '{name}'")
            self.step = f"{where}: job '{name}'"
            self._log(self.step)
            self.ctl.job_work(job["steps"], name, job.get("together", True))()
            names["last"] = _wrap({"ok": True, "op": "job", "name": name})
            return
        if "call" in st:
            name = fill(st["call"], names)
            params = fill(st.get("with") or {}, names)
            self._log(f"{where}: call {name}({', '.join(f'{k}={v}' for k, v in params.items())})")
            self._call(name, params, None, int(names.get("_depth", 0)) + 1)
            return
        if "set" in st:
            for k, v in (st["set"] or {}).items():
                key, val = str(fill(k, names)), fill(v, names)
                self._assign(key, val)
                names.update({key.split(".")[0]: self.vars.get(key.split(".")[0])})
                self._log(f"{where}: {key} = {val!r}")
            self._save_state()
            return
        if "if" in st:
            branch = "then" if evaluate(st["if"], names) else "else"
            self._run_steps(st.get(branch) or [], names, f"{where} {branch}")
            return
        if "repeat" in st:
            n = int(fill(st["repeat"], names) if isinstance(st["repeat"], str) else st["repeat"])
            for k in range(n):
                names["loop"] = k + 1
                self._run_steps(st["steps"], names, f"{where} ({k + 1}/{n})")
            return
        if "for_each" in st:
            seq = evaluate(st["for_each"], names)
            var = str(st.get("as", "item"))
            for k, x in enumerate(list(seq.keys()) if isinstance(seq, dict) else list(seq)):
                names[var] = x
                self._run_steps(st["steps"], names, f"{where} ({var}={x})")
            return
        if "try" in st:
            tries = 1 + int(st.get("retry", 0))
            for attempt in range(tries):
                try:
                    self._run_steps(st["try"], names, f"{where} try")
                    return
                except _Stop:
                    raise
                except Exception as e:  # noqa: BLE001
                    names["error"] = str(e)
                    if attempt + 1 < tries:
                        self._log(f"{where}: failed ({e}), trying again", "warn")
                        continue
                    if "catch" not in st:
                        raise
                    self._log(f"{where}: failed ({e}), catch", "warn")
                    self._run_steps(st["catch"], names, f"{where} catch")
            return
        if "wait_for" in st:
            name = str(fill(st["wait_for"], names))
            timeout = float(st.get("timeout", 0) or 0)
            ev = self.signals.setdefault(name, threading.Event())
            self.step = f"{where}: waiting for '{name}'"
            self.ctl.status = f"Script: {self.step}..."
            self.emit("waiting", {"signal": name})
            t0 = time.monotonic()
            while not ev.wait(0.1):
                self._check_stop()
                if timeout and time.monotonic() - t0 > timeout:
                    if "else" in st:
                        self._run_steps(st["else"], names, f"{where} timeout")
                        return
                    raise ScriptError(f"no '{name}' signal within {timeout:g} s")
            ev.clear()
            return
        if "wait" in st:
            end = time.monotonic() + float(fill(st["wait"], names))
            while time.monotonic() < end:
                self._check_stop()
                time.sleep(min(0.1, max(0.0, end - time.monotonic())))
            return
        if "emit" in st:
            data = fill(st.get("data") or {}, names)
            self.emit(str(fill(st["emit"], names)), data)
            self._log(f"{where}: emit {st['emit']} {data}")
            return
        if "check" in st:
            at = str(fill(st["check"], names))
            color = fill(st.get("color", "any"), names)
            colors = None if color in (None, "", "any") else ([color] if isinstance(color, str) else list(color))
            grip_z = float(fill(st.get("grip_z", 30), names))
            self.step = f"{where}: check {at}"
            self.ctl.status = f"Script: {self.step}..."
            found = self.ctl.check_lid(at, colors, grip_z)
            names["last"] = _wrap({"ok": True, "op": "check", "at": at, **found})
            self._log(f"{where}: {at}: " + (f"a {found['color']} lid" if found["found"] else "no vial"))
            if st.get("save_as"):
                key = str(fill(st["save_as"], names))
                self._assign(key, found["color"] if found["found"] else "empty")
                names[key.split(".")[0]] = self.vars.get(key.split(".")[0])
                self._save_state()
            return
        if "log" in st:
            self._log(str(fill(st["log"], names)))
            return
        if "fail" in st:
            raise ScriptError(str(fill(st["fail"], names)))
        raise ScriptError(f"{where}: don't know how to run {st}")

    def _assign(self, key: str, value) -> None:
        parts = key.split(".")
        d = self.vars
        for p in parts[:-1]:
            if not isinstance(d.get(p), dict):
                d[p] = {}
            d = d[p]
        d[parts[-1]] = value
