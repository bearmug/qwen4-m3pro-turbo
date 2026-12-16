"""Dependency-aware context selection, using only the Python standard library.

The budget is a count of near-uniform chunks, not a model-token guarantee.
Symbol resolution is static and lexical (not a Python runtime or C++ compiler).
"""
from __future__ import annotations

import math
import posixpath
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal
from typing import Iterable, Sequence

WORD = re.compile(r"\w+", re.UNICODE)
IDENT = re.compile(r"\b[A-Za-z_]\w*\b")
TERM_PART = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|[0-9]+|[A-Z]+")
COMPOUND = re.compile(r"_|[a-z][A-Z]")
STOP = frozenset("a an and are as at by does for from how in is it of on or that the to what when which who with".split())
QUERY_NAME = re.compile(r"`([^`]+)`|\b(?:[A-Za-z0-9]*_[A-Za-z0-9_]+|[a-z]+[A-Z]\w*|[A-Z][a-z]+[A-Z]\w*|[A-Z][A-Z_0-9]+)\b")
PY_DEF = re.compile(r"(?m)^[ \t]*(?:(?:async\s+)?def\s+(\w+)|class\s+(\w+)|([A-Z][A-Z_0-9]*)(?:[ \t]*:[^=\n]+)?[ \t]*=(?!=))")
PY_MEMBER = re.compile(r"\b([A-Za-z_]\w*)\s*\.\s*([A-Za-z_]\w*)")
PY_IMPORT = re.compile(r"(?m)^[ \t]*(?:from ([.\w]+) import[ \t]*(\([^)]*\)|[^\n;]+)|import[ \t]+([^\n;]+))")
CPP_EXT = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".m", ".mm", ".metal", ".inl", ".ipp"}
CPP_TYPE = re.compile(r"(?:\b(?:struct|class|union|enum(?:\s+class)?)|@interface|@implementation|@protocol)"
                      r"\s+(\w+)|\busing\s+(\w+)\s*=")
OBJC_DEF = re.compile(r"(?m)^[ \t]*[-+][ \t]*\([^\n)]*\)[ \t]*(\w+)")
CPP_FN = re.compile(
    r"(?m)^[ \t]*(?:\[\[[^\n]*?\]\][ \t]*)?(?:[\w:<>,*&~]+[ \t]+)*"
    r"((?:\w+::)*~?\w+)[ \t]*\((?:[^(){};]|\([^(){};]*\))*\)"
    r"[ \t\r\n]*(?:(?:const|noexcept|override|final)\s*)*(?:\{|;|:[^;{}]*\{)"
)
CPP_NONDEF = re.compile(r"^\s*(?:return|co_return|throw|if|else|switch|for|while|catch|static_assert|using|case)\b")
CPP_CONSTANT = re.compile(r"\b(k[A-Z]\w*|[A-Z][A-Z_0-9]+)\s*(?:\[[^\]\n]*\]\s*)?=(?!=)")
CPP_CONSTEXPR = re.compile(r"\bconstexpr\b([^;{}\n]*)")
CPP_VALUE = re.compile(r"\b([A-Za-z_]\w*)\s*(?:\[[^\]\n]*\]\s*)?=(?!=)")
CPP_MACRO = re.compile(r"(?m)^\s*#\s*define[ \t]+(\w+)")
CPP_INCLUDE = re.compile(r'(?m)^[ \t]*#[ \t]*(?:include|import)[ \t]*["<]([^">\n]+)[">]')
PSO = re.compile(r"\b(pso[_A-Za-z0-9]+)\s*=(?!=)")
PY_NOISE = re.compile(r'''(?s)\x27\x27\x27.*?(?:\x27\x27\x27|\Z)|""".*?(?:"""|\Z)|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|\#[^\n]*''')
CPP_NOISE = re.compile(r'''//[^\n]*|/\*(?s:.*?)(?:\*/|\Z)|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*' ''', re.X)
PIPELINE_LITERAL = re.compile(r'"([A-Za-z_]\w*|[\w./-]+\.metal)"')
BOUNDARY = re.compile(r"\s*(?:@|(?:async )?def\b|class\b|struct\b|enum\b|kernel\b|template\b|#(?:\s|define))|[^\n]+\)\s*(?:const\s*)?\{")
ENTITY = re.compile(r"(?<!\w)(?:[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)+|[A-Za-z]+\d+[A-Za-z0-9]*)(?!\w)")


@dataclass(frozen=True)
class Document:
    path: str
    text: str
    start_line: int = 1


@dataclass(frozen=True)
class Chunk:
    path: str
    index: int  # zero-based within path, even when supplied as multiple excerpts
    text: str
    start_line: int
    end_line: int  # inclusive

    def render(self) -> str:
        newline = "" if self.text.endswith("\n") else "\n"
        return f"--- {self.path}#{self.index} L{self.start_line}-{self.end_line} ---\n{self.text}{newline}"


def render_chunks(chunks: Iterable[Chunk]) -> str:
    return "".join(chunk.render() for chunk in chunks)


def split_documents(documents: Iterable[Document], *, chunk_chars: int = 900) -> tuple[Chunk, ...]:
    """Split near declarations or paragraph breaks; use lines for oversized bodies.

    Defaults to ~150–300 tokens by the 4-chars/token heuristic. Small documents,
    trailing pieces, and pathological long lines need not meet the lower bound.
    Raw chunk text is lossless, including whitespace.
    """
    if chunk_chars < 40:
        raise ValueError("chunk_chars must be >= 40")
    low, high = chunk_chars * 2 // 3, chunk_chars * 4 // 3
    counters: Counter[str] = Counter()
    chunks = []
    for doc in documents:
        text, line, start = doc.text, doc.start_line, 0
        while start < len(text):
            end = min(start + high, len(text))
            if end < len(text):
                cuts = []
                p = text.find("\n", start + low - 1, end)
                while p != -1:
                    after = p + 1
                    line_end = text.find("\n", after, after + 180)
                    next_line = text[after:line_end if line_end >= 0 else after + 180]
                    bonus = 0.30 if BOUNDARY.match(next_line) else 0.0
                    if p > start and text[p - 1] == "\n":
                        bonus += 0.25
                    if next_line[:1].isspace():
                        bonus -= 0.06
                    cuts.append((bonus - abs(after - start - chunk_chars) / chunk_chars, after))
                    p = text.find("\n", after, end)
                if cuts:
                    end = max(cuts)[1]
                else:
                    # A clean short line beats slicing the start of the next line.
                    p = text.rfind("\n", start, end)
                    if p >= start:
                        end = p + 1
                    else:
                        p = text.rfind(" ", start + low, end)
                        if p >= 0:
                            end = p + 1
            part = text[start:end]
            newlines = part.count("\n")
            chunks.append(Chunk(doc.path, counters[doc.path], part, line,
                                line + newlines - int(part.endswith("\n"))))
            counters[doc.path] += 1
            line += newlines
            start = end
    return tuple(chunks)


def _terms(text: str, cache: dict[str, tuple[str, ...]]):
    for term in WORD.findall(text):
        tokens = cache.get(term)
        if tokens is None:
            tokens = (term.lower(),)
            if COMPOUND.search(term):
                tokens += tuple(part.lower() for part in TERM_PART.findall(term))
            cache[term] = tokens
        yield from tokens


class _BM25:
    def __init__(self, chunks: Sequence[Chunk]):
        cache: dict[str, tuple[str, ...]] = {}
        self.docs = [Counter(_terms(f"{c.path}\n{c.text}", cache)) for c in chunks]
        lengths = [sum(doc.values()) for doc in self.docs]
        mean = (sum(lengths) / max(1, len(lengths))) or 1
        self.norms = [1.2 * (0.25 + 0.75 * length / mean) for length in lengths]
        self.df = Counter(t for doc in self.docs for t in doc)
        self.idf = {t: math.log1p((len(chunks) - df + 0.5) / (df + 0.5)) for t, df in self.df.items()}

    def scores(self, query: str) -> list[float]:
        terms = Counter(t for t in _terms(query, {}) if t in self.idf)
        content = [(t, n) for t, n in terms.items() if t not in STOP]
        weights = [(t, n * self.idf[t] * 2.2) for t, n in (content or terms.items())]
        return [sum(w * doc[t] / (doc[t] + norm) for t, w in weights if t in doc)
                for doc, norm in zip(self.docs, self.norms)]


@dataclass
class _Symbols:
    definitions: set[str]
    names: set[str]
    links: set[str]
    aliases: dict[str, tuple[str, str]]  # local -> (module, original), empty original for modules
    entities: set[str]
    members: dict[str, set[str]]


def _mask(match: re.Match) -> str:
    return "\n".join(" " * len(line) for line in match[0].split("\n"))


def _mask_cpp(match: re.Match) -> str:
    if PIPELINE_LITERAL.fullmatch(match[0]):
        return " " + match[0][1:-1] + " "
    return _mask(match)


def _clean_chunks(chunks: Sequence[Chunk]):
    """Mask comments/strings across contiguous chunks without shifting offsets."""
    start = 0
    while start < len(chunks):
        first = chunks[start]
        end = start + 1
        while end < len(chunks) and chunks[end].path == first.path:
            prev = chunks[end - 1]
            if chunks[end].start_line != prev.start_line + prev.text.count("\n"):
                break
            end += 1
        ext = posixpath.splitext(first.path)[1].lower()
        group = chunks[start:end]
        combined = "".join(c.text for c in group)
        if ext in {".py", ".pyi"}:
            combined = PY_NOISE.sub(_mask, combined)
        elif ext in CPP_EXT:
            combined = CPP_NOISE.sub(_mask_cpp, combined)
        offset = 0
        for chunk in group:
            yield ext, combined[offset:offset + len(chunk.text)]
            offset += len(chunk.text)
        start = end


def _symbols(ext: str, text: str, clean: str) -> _Symbols:
    definitions, names, links, aliases = set(), set(), set(), {}
    members: dict[str, set[str]] = defaultdict(set)
    if ext in {".py", ".pyi"}:
        definitions.update(name for match in PY_DEF.findall(clean) for name in match if name)
        for module, imported, modules in PY_IMPORT.findall(clean):
            for item in (imported.strip("()") if module else modules).split(","):
                match = re.fullmatch(r"\s*([.\w]+)(?:\s+as\s+(\w+))?\s*", item)
                if not match:
                    continue
                original, alias = match.groups()
                if module:
                    aliases[alias or original] = (module, original)
                else:
                    aliases[alias or original.split(".")[0]] = (original, "")
        names.update(IDENT.findall(clean))
        for receiver, member in PY_MEMBER.findall(clean):
            members[receiver].add(member)
    elif ext in CPP_EXT:
        links.update(m[1] for m in CPP_INCLUDE.finditer(text) if "#" in clean[m.start():m.start(1)])
        definitions.update(name for match in CPP_TYPE.findall(clean) for name in match if name)
        definitions.update(OBJC_DEF.findall(clean))
        definitions.update(CPP_MACRO.findall(clean))
        definitions.update(CPP_CONSTANT.findall(clean))
        definitions.update(PSO.findall(clean))
        for declaration in CPP_CONSTEXPR.findall(clean):
            definitions.update(CPP_VALUE.findall(declaration))
        for match in CPP_FN.finditer(clean):
            name = match[1].rsplit("::", 1)[-1]
            prefix = clean[match.start():match.start(1)]
            if not CPP_NONDEF.match(match[0]) and (prefix.strip() or "{" in match[0]):
                definitions.add(name)
        names.update(IDENT.findall(clean))
    # Rare structured entities are useful when no code definition exists (logs/prose).
    return _Symbols(definitions, names, links, aliases, set(ENTITY.findall(text)), members)


def _targets(link: str, origin: str, paths: set[str], *, python: bool) -> set[str]:
    directory = posixpath.dirname(origin)
    if python:
        dots = len(link) - len(link.lstrip("."))
        relative = link.strip(".").replace(".", "/")
        for _ in range(max(0, dots - 1)):
            directory = posixpath.dirname(directory)
        stems = {relative + ext for ext in (".py", ".pyi", "/__init__.py")} if relative else {"__init__.py"}
    else:
        stems = {link}
    local = {posixpath.normpath(posixpath.join(directory, stem)) for stem in stems} & paths
    if local or (python and dots):
        return local
    return {p for p in paths if any(p == stem or p.endswith("/" + stem) for stem in stems)}


def _dependency_selection(chunks: Sequence[Chunk], query: str, scores: list[float], ranked: list[int],
                          budget: int) -> set[int]:
    symbols = [_symbols(ext, c.text, clean) for c, (ext, clean) in zip(chunks, _clean_chunks(chunks))]
    definitions, mentions, entities, by_path = (defaultdict(list) for _ in range(4))
    imports: dict[str, dict[str, tuple[str, str]]] = defaultdict(dict)
    includes: dict[str, set[str]] = defaultdict(set)
    for i, (c, s) in enumerate(zip(chunks, symbols)):
        by_path[c.path].append(i)
        imports[c.path].update(s.aliases)
        includes[c.path].update(s.links)
        for d in s.definitions:
            definitions[d].append(i)
        for e in s.entities:
            entities[e].append(i)
    for i, s in enumerate(symbols):
        for name in s.names & definitions.keys():
            mentions[name].append(i)

    paths = set(by_path)
    resolved_includes = {p: set().union(*(_targets(link, p, paths, python=False) for link in links))
                         for p, links in includes.items()}
    resolved_imports = {p: {a: (_targets(link, p, paths, python=True), original)
                            for a, (link, original) in aliases.items()}
                        for p, aliases in imports.items()}
    first = min(budget, max(1, budget // 3))
    anchors = {name for m in QUERY_NAME.finditer(query) for name in IDENT.findall(m[1] or m[0])}
    # Rescore lexical seeds by exact code anchors; ordinary prose uses pure BM25.
    seed_ranked = sorted(ranked, key=lambda i: (-len(anchors & symbols[i].definitions),
                                                -len(anchors & symbols[i].names), -scores[i], i))
    frontier = [i for i in seed_ranked[:first] if scores[i] > 0]
    selected = set(frontier)
    closure_budget = budget - budget // 6  # reserve lexical fallback when the graph is dense
    for hop in range(2):
        if not frontier or len(selected) == closure_budget:
            break
        candidates: dict[int, float] = {}
        for i in frontier:
            source, s = chunks[i], symbols[i]
            edges: dict[int, float] = defaultdict(float)
            visible = resolved_includes[source.path]
            for name in sorted(s.names & definitions.keys()):
                dest = definitions[name]
                strength = 7.0 / math.sqrt(len(dest))
                for j in dest:
                    if j == i:
                        continue
                    path = chunks[j].path
                    scope_bonus = 1.4 if path == source.path or path in visible else 1.0
                    edges[j] += strength * scope_bonus
            for alias, (modules, original) in sorted(resolved_imports[source.path].items()):
                if alias not in s.names or not modules:
                    continue
                for name in sorted({original} if original else s.members.get(alias, ())):
                    for j in definitions.get(name, ()):
                        if chunks[j].path in modules:
                            edges[j] += 9.0
                if alias in s.aliases:
                    for path in sorted(modules):
                        edges[by_path[path][0]] += 1.5
            # Reverse links can connect a declaration to its binding/caller; common
            # fan-out is capped so ubiquitous symbols never flood a frontier.
            for name in sorted(s.definitions):
                refs = mentions[name]
                if len(refs) <= 8:
                    for j in refs:
                        edges[j] += 4.0 / math.sqrt(len(refs))
            for link in sorted(s.links):
                for path in sorted(_targets(link, source.path, paths, python=False)):
                    edges[by_path[path][0]] += 2.0
            for e in sorted(s.entities):
                if 1 < len(entities[e]) <= 4:
                    for j in entities[e]:
                        edges[j] += 1.0
            for j in (i - 1, i + 1):
                if (0 <= j < len(chunks) and chunks[j].path == source.path
                        and abs(chunks[j].index - source.index) == 1
                        and 0 <= max(chunks[j].start_line, source.start_line) - min(chunks[j].end_line, source.end_line) <= 1):
                    edges[j] += 1.4  # bounded fallback for split function bodies
            for j, value in edges.items():
                if j not in selected:
                    candidates[j] = max(candidates.get(j, 0.0), value)
        slots = closure_budget - len(selected)
        if hop == 0 and slots > 1:
            slots = (slots + 1) // 2
        frontier = sorted(candidates, key=lambda j: (-(candidates[j] + math.log1p(scores[j])), -scores[j], j))[:slots]
        selected.update(frontier)
    for i in ranked:
        if len(selected) >= budget:
            break
        selected.add(i)
    return selected


def select_chunks(chunks: Sequence[Chunk], query: str, *, mode: str = "dep_closure",
                  target_ratio: float = 0.25, max_chunks: int | None = None) -> tuple[Chunk, ...]:
    """BM25 or exactly two frontier expansions. max_chunks overrides target_ratio."""
    if mode not in {"bm25", "dep_closure"}:
        raise ValueError(f"unknown compression mode: {mode}")
    if max_chunks is not None and (type(max_chunks) is not int or max_chunks < 0):
        raise ValueError("max_chunks must be a nonnegative integer")
    if not 0 < target_ratio <= 1:
        raise ValueError("target_ratio must be in (0, 1]")
    budget = min(len(chunks), max_chunks if max_chunks is not None else max(1, int(len(chunks) * target_ratio)))
    if budget == 0:
        return ()
    if budget == len(chunks):
        return tuple(chunks)
    scores = _BM25(chunks).scores(query)
    ranked = sorted(range(len(chunks)), key=lambda i: (-scores[i], i))
    chosen = ranked[:budget] if mode == "bm25" else _dependency_selection(chunks, query, scores, ranked, budget)
    return tuple(chunks[i] for i in sorted(chosen))


def compress(documents: Iterable[Document], query: str, *, mode: str = "dep_closure",
             target_ratio: float = 0.25, max_chunks: int | None = None) -> tuple[Chunk, ...]:
    """Convenience API for one-shot compression (render with render_chunks)."""
    return select_chunks(split_documents(documents), query, mode=mode,
                         target_ratio=target_ratio, max_chunks=max_chunks)


NORMALIZER_VERSION = "trackc-v1"
_THINK = re.compile(r"<think\s*>.*?</think\s*>", re.I | re.S)
_FENCE = re.compile(r"```(?:[\w+-]*[ \t]*\r?\n)?(.*?)```", re.S)
_NUMBER = re.compile(r"[+-]?(?:(?:[0-9]+(?:[_,][0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,3})?")


def normalize_answer(text: str) -> str:
    """Frozen Track C v1: preserve identifier case; never extract from prose."""
    text = _THINK.sub("", text)
    text = _FENCE.sub(r"\1", text)
    text = re.sub(r"\*\*(.*?)\*\*|`+([^`]+)`+", lambda m: m[1] if m[1] is not None else m[2], text, flags=re.S)
    text = " ".join(text.split()).rstrip(".,;:!?。！？").rstrip()
    if _NUMBER.fullmatch(text):
        value = Decimal(text.replace(",", "").replace("_", ""))
        number = format(value, "f")
        return "0" if value.is_zero() else (number.rstrip("0").rstrip(".") if "." in number else number)
    return re.sub(r"(?<=\w)\s*::\s*(?=\w)", "::", text)
