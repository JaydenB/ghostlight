#!/usr/bin/env python3
"""cu2msl.py - build the Metal backend's sources from the CUDA ones.

The .cu files stay the only copy of every kernel. For one X.cu this writes:

  X.metal.inc   the kernels, plus every device function / struct / constant they
                reach in the shared headers, as Metal Shading Language wrapped in
                a C++ raw string. Compiled by the Metal driver at run time.
  X.host.cpp    X.cu with each kernel body replaced by a launcher that packs the
                arguments and hands them to metal_runtime.mm. Everything else is
                the CUDA host code verbatim, built against metal/shim/.

This is a translator for the CUDA subset these files use, not for CUDA at large.
What it relies on:

  * References and pointers need an address space in Metal. Types in DEVICE_REFS
    only ever live in uploaded buffers, so a reference to one is `device`; any
    other reference is to a local, so `thread`. Pointers are `device` in kernels
    and structs; in helper functions a pointer to const is `device` and a mutable
    one is an out-parameter, so `thread`.
  * Methods need the address space of `this` too: see METHOD_SPACES.

A construct outside the subset fails the Metal compile; it cannot silently
change a kernel's meaning.
"""
import argparse
import itertools
import re
import sys
from pathlib import Path

# Types that kernels only ever reference inside uploaded buffers.
DEVICE_REFS = {
    "Surface", "Coating", "CoatingTable1D", "ApertureProfile", "ApertureSample",
    "GPUPair", "GPUSource", "GPUSpectralSample", "GPUGateSource", "PSFGpuSource",
    "GPUStarSource", "GPUVeilSource", "KeepMap",
}
# Address spaces `this` is found in. Default: thread only.
METHOD_SPACES = {
    "Surface": ("device",),
    "ApertureProfile": ("thread", "device"),   # on Surface, and inside PupilMask
}

SCALARS = ["float", "int", "bool", "uint", "uchar", "ulong", "long", "size_t",
           "uint8_t", "uint32_t", "float2", "float3", "float4", "int2",
           "cudaTextureObject_t"]

DEVICE_FN = re.compile(r"\b(__device__|GHL_\w+_HD)\b")
QUALIFIERS = re.compile(
    r"\b(__host__|__device__|__global__|__forceinline__|GHL_\w+_HD)\b"
    r"|\b__launch_bounds__\s*\([^)]*\)")


# ---------------------------------------------------------------------------
# Scanning
# ---------------------------------------------------------------------------

def blank_comments(src):
    """Replace comments with spaces, keeping every offset and newline."""
    pat = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])+\'', re.S)

    def sub(m):
        t = m.group(0)
        return re.sub(r"[^\n]", " ", t) if t[0] == "/" else t
    return pat.sub(sub, src)


def match_close(s, i):
    """Index just past the bracket that closes s[i]."""
    pairs = {"(": ")", "{": "}", "[": "]"}
    stack = []
    while i < len(s):
        c = s[i]
        if c in "\"'":
            i += 1
            while s[i] != c:
                i += 2 if s[i] == "\\" else 1
        elif c in pairs:
            stack.append(pairs[c])
        elif stack and c == stack[-1]:
            stack.pop()
            if not stack:
                return i + 1
        i += 1
    raise ValueError("unbalanced brackets")


class Item:
    """One declaration: text, the names it introduces, and where it was found."""

    def __init__(self, text, start, end, ns):
        self.text, self.start, self.end, self.ns = text, start, end, ns
        self.names, self.kind = [], "other"
        head = QUALIFIERS.sub(" ", text)
        m = re.match(r"\s*(struct|class)\s+(\w+)\s*(?:final\s*)?[{:]", head)
        if m:
            self.kind, self.names = "struct", [m.group(2)]
            return
        m = re.match(r"\s*enum\s+(?:(class)\s+)?(\w+)\s*(?::\s*\w+\s*)?\{(.*)\}", head, re.S)
        if m:
            self.kind, self.names = "enum", [m.group(2)]
            if not m.group(1):
                self.names += re.findall(r"(\w+)\s*(?:=[^,]*)?(?:,|$)", m.group(3).strip())
            return
        op = re.search(r"\boperator\s*([^\s(\w]+)\s*\(", head)
        paren = head.find("(")
        eq = head.find("=")
        if op:
            self.kind, self.names = "function", ["operator" + op.group(1)]
        elif paren >= 0 and (eq < 0 or paren < eq):
            m = re.search(r"(\w+)\s*\($", head[:paren + 1])
            self.kind, self.names = "function", [m.group(1)] if m else []
        else:
            m = re.search(r"(\w+)\s*(?:\[[^\]]*\]\s*)*(?:=|;)", head)
            self.kind, self.names = "variable", [m.group(1)] if m else []

    @property
    def is_kernel(self):
        return "__global__" in self.text

    @property
    def on_device(self):
        if self.kind == "function":
            return self.is_kernel or bool(DEVICE_FN.search(self.text))
        if self.kind == "variable":
            return "constexpr" in self.text
        return self.kind in ("struct", "enum")


def parse_items(s, base=0, namespaces=True):
    """Split comment-free source into declarations at namespace (or class) depth."""
    items, i, ns = [], 0, []
    while True:
        m = re.compile(r"\s*").match(s, i)
        i = m.end()
        if i >= len(s):
            return items
        if s[i] == "#":                                   # directive, with continuations
            while True:
                e = s.find("\n", i)
                if e < 0:
                    return items
                cont = s[i:e].rstrip().endswith("\\")
                i = e + 1
                if not cont:
                    break
            continue
        if s[i] == "}":
            ns.pop()
            i += 1
            continue
        if s[i] == ";":
            i += 1
            continue
        m = re.compile(r"namespace\s*(\w*)\s*\{").match(s, i)
        if namespaces and m:
            ns.append(m.group(1))
            i = m.end()
            continue
        start, j = i, i
        seen_eq = seen_paren = False
        while True:
            c = s[j]
            if c == ";":
                j += 1
                break
            if c == "=" and not seen_paren and "operator" not in s[start:j]:
                seen_eq = True
            if c in "([{":
                j = match_close(s, j)
                if c == "(":
                    seen_paren = True
                if c == "{":
                    tag = re.match(r"\s*(struct|class|enum|union)\b", s[start:])
                    if seen_paren and not seen_eq and not tag:
                        break                             # end of a function body
                continue
            j += 1
        items.append(Item(s[start:j], base + start, base + j, [n for n in ns if n]))
        i = j


# ---------------------------------------------------------------------------
# Rewriting to MSL
# ---------------------------------------------------------------------------

def normalise(t):
    t = QUALIFIERS.sub(" ", t)
    t = re.sub(r"\[\[maybe_unused\]\]", " ", t)
    t = re.sub(r"^[ \t]*#pragma[^\n]*$", "", t, flags=re.M)
    t = re.sub(r"\bunsigned\s+long\s+long\b", "ulong", t)
    t = re.sub(r"\blong\s+long\b", "long", t)
    t = re.sub(r"\bunsigned\s+char\b", "uchar", t)
    t = re.sub(r"\bunsigned(\s+int)?\b", "uint", t)
    t = re.sub(r"\b(\d+)(u?)ll\b", r"\1\2l", t, flags=re.I)
    t = re.sub(r"\b__shared__\b", "threadgroup", t)
    t = re.sub(r"\b(half|vertex|fragment|kernel|constant)\b", r"\1_", t)   # Metal keywords
    return t


def add_spaces(t, types, mutable_ptr):
    names = "|".join(sorted(types, key=len, reverse=True))

    def ref(m):
        space = "device" if m.group(2) in DEVICE_REFS else "thread"
        return f"{space} {m.group(1) or ''}{m.group(2)}& "

    def ptr(m):
        space = "device" if m.group(1) else mutable_ptr
        return f"{space} {m.group(1) or ''}{m.group(2)}* "
    t = re.sub(rf"(\bconst\s+)?\b({names})\s*&\s*(?=[A-Za-z_])", ref, t)
    return re.sub(rf"(\bconst\s+)?\b({names})\s*\*\s*(?=[A-Za-z_),])", ptr, t)


def split_function(t):
    """(text up to and including the parameter list, the rest)."""
    p = t.index("(", t.index("operator") + 8) if "operator" in t else t.index("(")
    e = match_close(t, p)
    return t[:p], t[p:e], t[e:]


def emit_function(item, types, method_of=None):
    t = add_spaces(normalise(item.text), types, "thread")
    head, params, rest = split_function(t)
    params = re.sub(r"\bconst\s+float\s+(\w+)\s*\[\d+\]", r"device const float* \1", params)
    head = re.sub(r"\bstatic\s+", "", head)
    if method_of is None:
        return head + params + rest
    m = re.match(r"\s*const\b", rest)
    if not m:                                             # constructor or mutator
        return head + params + rest
    body = rest[m.end():]
    return "\n".join(f"{head}{params} const{'' if sp == 'thread' else ' ' + sp}{body}"
                     for sp in METHOD_SPACES.get(method_of, ("thread",)))


def emit_struct(item, types):
    name, t = item.names[0], item.text
    b = t.index("{")
    e = match_close(t, b)
    out = []
    for it in parse_items(t[b + 1:e - 1], namespaces=False):
        if it.kind == "function":
            if it.on_device:                              # host-only methods are dropped
                out.append(emit_function(it, types, method_of=name))
        else:
            out.append(add_spaces(normalise(it.text), types, "device"))
    return f"struct {name} {{\n" + "\n".join(out) + "\n};"


def emit(item, types):
    if item.kind == "struct":
        body = emit_struct(item, types)
    elif item.kind == "function":
        body = emit_function(item, types)
    elif item.kind == "variable":
        body = re.sub(r"^\s*(static\s+)?constexpr\s+", "constexpr constant ",
                      normalise(item.text))
    else:
        body = normalise(item.text)
    for ns in reversed(item.ns):
        body = f"namespace {ns} {{\n{body}\n}}"
    return body


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------

def split_params(params):
    out, depth, cur = [], 0, ""
    for c in params.strip()[1:-1]:
        depth += c in "(<[{"
        depth -= c in ")>]}"
        if c == "," and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += c
    return [" ".join(p.split()) for p in out + [cur] if p.strip()]


class Kernel:
    def __init__(self, item):
        self.item, self.name = item, item.names[0]
        head, params, self.body = split_function(QUALIFIERS.sub(" ", item.text))
        self.params = split_params(params)
        self.args = [re.search(r"(\w+)$", p).group(1) for p in self.params]
        m = re.search(r"template\s*<([^>]*)>", head)
        self.tparams = [p.split()[-1] for p in m.group(1).split(",")] if m else []
        if m and any(p.split()[0] != "bool" for p in m.group(1).split(",")):
            raise ValueError(f"{self.name}: only bool template parameters are supported")
        self.shared = "__shared__" in item.text

    def msl(self, types):
        fields = "\n".join("    " + add_spaces(normalise(p), types, "device") + ";"
                           for p in self.params)
        unpack = "\n".join(
            "    " + re.sub(r"(\w+)$", r"\1 = _a.\1", add_spaces(normalise(p), types, "device")) + ";"
            for p in self.params)
        body = add_spaces(normalise(self.body), types, "device").strip()
        sig = (f"constant {self.name}_args& _a [[buffer(0)]], constant GhlLaunch& _l [[buffer(1)]], "
               "uint3 _g [[thread_position_in_grid]]")
        tmpl = "template<" + ", ".join("bool " + p for p in self.tparams) + ">\n" if self.tparams else ""
        out = [f"struct {self.name}_args {{\n{fields}\n}};",
               f"{tmpl}[[kernel]] void {self.name}({sig})\n{{\n"
               "    const uint3 blockDim(_l.block, 1u, 1u);\n"
               "    const uint3 gridDim(_l.grid_x, _l.grid_y, _l.grid_z);\n"
               "    const uint3 threadIdx(_g.x % _l.block, 0u, 0u);\n"
               "    const uint3 blockIdx(_g.x / _l.block + _l.base_x, _g.y + _l.base_y, _g.z);\n"
               "    (void)blockDim; (void)gridDim; (void)threadIdx; (void)blockIdx;\n"
               f"{unpack}\n{body}\n}}"]
        for combo in itertools.product((False, True), repeat=len(self.tparams)):
            if combo:
                host = "_".join([self.name] + [str(int(v)) for v in combo])
                args = ", ".join(str(v).lower() for v in combo)
                out.append(f'template [[host_name("{host}")]] [[kernel]] void '
                           f"{self.name}<{args}>(constant {self.name}_args&, constant GhlLaunch&, uint3);")
        return "\n".join(out)

    def launcher(self, tu):
        """Host replacement: same name and template arguments, launch config first."""
        tmpl = "template<" + ", ".join("bool " + p for p in self.tparams) + ">\n" if self.tparams else ""
        name = f'std::string("{self.name}")' + "".join(
            f' + ({p} ? "_1" : "_0")' for p in self.tparams)
        fields = " ".join(p + ";" for p in self.params)
        return (f"{tmpl}static void {self.name}(dim3 _grid, dim3 _block, {', '.join(self.params)})\n"
                f"{{\n    struct Args {{ {fields} }} _args{{ {', '.join(self.args)} }};\n"
                f'    ghl_metal_launch("{tu}", k_{tu}_msl, ({name}).c_str(), _grid, _block, '
                f"&_args, sizeof(_args), {str(self.shared).lower()});\n}}\n")


# ---------------------------------------------------------------------------

def includes(path, seen):
    """Local headers reachable from path, dependencies first."""
    out = []
    for inc in re.findall(r'^\s*#\s*include\s+"([^"]+)"', path.read_text(encoding="utf-8"), re.M):
        p = path.parent / inc
        if p.exists() and p not in seen:
            seen.add(p)
            out += includes(p, seen) + [p]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("source", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prelude", type=Path, required=True)
    a = ap.parse_args()

    tu = a.source.stem
    src = a.source.read_text(encoding="utf-8")
    clean = blank_comments(src)
    own = parse_items(clean)
    kernels = [Kernel(i) for i in own if i.is_kernel]

    pool = []
    for h in includes(a.source, set()):
        pool += [i for i in parse_items(blank_comments(h.read_text(encoding="utf-8"))) if i.on_device]
    pool += [i for i in own if i.on_device and not i.is_kernel]

    # Everything the kernels reach, by name, transitively.
    def words(item):
        if item.kind != "struct":
            return set(re.findall(r"\w+", item.text))
        b = item.text.index("{")
        inner = parse_items(item.text[b + 1:match_close(item.text, b) - 1], namespaces=False)
        return set(re.findall(r"\w+", " ".join(
            i.text for i in inner if i.kind != "function" or i.on_device)))
    want = set().union(*(words(k.item) for k in kernels)) if kernels else set()
    keep = set()
    while True:
        new = [i for i in pool if i not in keep
               and (want & set(i.names) or (i.names and i.names[0].startswith("operator")
                                            and "Vec3f" in want))]
        if not new:
            break
        for i in new:
            keep.add(i)
            want |= words(i)
    used = [i for i in pool if i in keep]
    types = set(SCALARS) | {i.names[0] for i in used if i.kind in ("struct", "enum")}
    types |= {k.name + "_args" for k in kernels}

    host = src
    for k in sorted(kernels, key=lambda k: -k.item.start):
        line = src.count("\n", 0, k.item.end) + 1
        host = (host[:k.item.start] + k.launcher(tu)
                + f'#line {line} "{a.source.name}"\n' + host[k.item.end:])
    host = re.sub(r"<<<(.*?)>>>\s*\(", r"(\1, ", host)

    a.out.mkdir(parents=True, exist_ok=True)
    note = f"// Generated by cu2msl.py from {a.source.name}. Do not edit.\n"
    if kernels:
        msl = "\n\n".join([a.prelude.read_text(encoding="utf-8")]
                          + [emit(i, types) for i in used] + [k.msl(types) for k in kernels])
        msl = re.sub(r"\n\s*\n(\s*\n)+", "\n\n", msl)
        (a.out / f"{tu}.metal").write_text(msl, encoding="utf-8")
        (a.out / f"{tu}.metal.inc").write_text(
            f'{note}static const char k_{tu}_msl[] = R"GHLMSL(\n{msl}\n)GHLMSL";\n', encoding="utf-8")
    (a.out / f"{tu}.host.cpp").write_text(
        note + '#include <cuda_runtime.h>\n#include "metal_runtime.h"\n'
        + (f'#include "{tu}.metal.inc"\n' if kernels else "")
        + f'#line 1 "{a.source.name}"\n' + host, encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
