"""A10 implementation. Dense signed and nonnegative maps use separate SGEMMs."""

import ctypes as C
import hashlib
from functools import lru_cache
from pathlib import Path

import torch

from .jets import keys, partitions
from .rule import densities, signs

FLAGS = [
    "--std=c++17",
    "--gpu-architecture=sm_86",
    "--fmad=false",
    "--ftz=false",
    "--prec-div=true",
    "--prec-sqrt=true",
]
DEVICE = torch.device("cuda:0")


def source(s):
    ind = keys(s)

    def array(a):
        return str(a).replace("[", "{").replace("]", "}")

    def cut(p, j):
        rest = list(p)
        idx = [p.count(j)]
        for _ in range(2):
            if j in rest:
                rest.remove(j)
            idx.append(ind.index(tuple(rest)))
        return idx

    def choose(p, mask):
        return ind.index(tuple(j for k, j in enumerate(p) if mask & (1 << k)))

    def indices(i):
        return [ind.index(tuple(sorted((i, i, j, j)))) for j in range(s)] + [
            ind.index((i, i, s - 1))
        ]

    prefix = f"""
constexpr int S = {s}, J = {len(ind)};
__constant__ int order[J] = {array([len(p) for p in ind])};
__constant__ int axis[J][4] = {array([list(p) + [0] * (4 - len(p)) for p in ind])};
__constant__ int subset[J][16] = {array([[choose(p, m) for m in range(16)] for p in ind])};
__constant__ int cut[S-1][J][3] = {array([[cut(p, j) for p in ind] for j in range(s - 1)])};
__constant__ int op[S][S+1] = {array([indices(i) for i in range(s)])};
"""
    cases = []
    for k in range(5):
        terms = []
        for blocks in partitions(tuple(range(k))):
            term = f"G({len(blocks)})"
            for block in blocks:
                term += f"*X({sum(1 << i for i in block)})"
            terms.append(term)
        cases.append(f"case {k}: t = " + " + ".join(terms) + "; break;")
    code = Path(__file__).with_name("transport.cu").read_text()
    return prefix + code.replace("REPLACE_PARTITIONS", "\n".join(cases))


def check(result):
    if int(result[0]):
        raise RuntimeError(result)
    if len(result) > 1:
        return result[1]


@lru_cache(None)
def compile_module(s):
    from cuda.bindings import nvrtc as nv

    text = source(s).encode()
    prog = check(nv.nvrtcCreateProgram(text, b"transport.cu", 0, [], []))
    try:
        res = nv.nvrtcCompileProgram(prog, len(FLAGS), [f.encode() for f in FLAGS])
        if int(res[0]):
            log = bytearray(check(nv.nvrtcGetProgramLogSize(prog)))
            check(nv.nvrtcGetProgramLog(prog, log))
            raise RuntimeError(log.decode())
        cubin = bytearray(check(nv.nvrtcGetCUBINSize(prog)))
        check(nv.nvrtcGetCUBIN(prog, cubin))
    finally:
        check(nv.nvrtcDestroyProgram(prog))
    return Module(bytes(cubin)), hashlib.sha256(text).hexdigest(), hashlib.sha256(cubin).hexdigest()


class Module:
    def __init__(self, binary):
        self.lib = C.CDLL("libcuda.so.1")
        self.mod = C.c_void_p()
        self.functions = {}
        check((self.lib.cuModuleLoadData(C.byref(self.mod), C.c_char_p(binary)),))
        for name in ("activate", "seed", "chain", "mask", "curvature", "point", "residual"):
            func = C.c_void_p()
            check((self.lib.cuModuleGetFunction(C.byref(func), self.mod, name.encode()),))
            self.functions[name] = func

    def __call__(self, name, n, rows, *args):
        ptr = C.c_void_p
        if not (0 < n * rows * 6 < 2**31):
            raise ValueError("kernel indexing overflow")
        values = [C.c_int(n)]
        for x in args:
            if isinstance(x, int):
                values.append(C.c_int(x))
            elif x.dtype == torch.float32 and x.device == DEVICE and x.is_contiguous():
                values.append(ptr(x.data_ptr()))
            else:
                raise ValueError("expected contiguous FP32 cuda:0")
        params = (ptr * len(values))(*[C.addressof(i) for i in values])
        stream = ptr(torch.cuda.current_stream(DEVICE).cuda_stream)
        check(
            (
                self.lib.cuLaunchKernel(
                    self.functions[name],
                    (n + 127) // 128,
                    rows,
                    1,
                    128,
                    1,
                    1,
                    0,
                    stream,
                    params,
                    None,
                ),
            )
        )


class Engine:
    def __init__(self, net):
        if (
            torch.cuda.device_count() != 1
            or torch.cuda.get_device_capability() != (8, 6)
            or torch.cuda.get_device_name() != "NVIDIA A10"
            or torch.cuda.current_device() != 0
            or torch.get_float32_matmul_precision() != "highest"
            or torch.backends.cuda.matmul.allow_tf32
            or torch.is_autocast_enabled()
        ):
            raise RuntimeError("requires one A10 with TF32 and autocast off")
        self.net = net
        self.s = net.s
        self.J = len(keys(net.s))
        self.heat = int(net.heat)
        self.call, self.source_sha, self.binary_sha = compile_module(self.s)
        self.sg = signs(net.layers[0][0])
        self.abs_weights = [w.abs() for w, _ in net.layers[1:]]

    def curvature(self, y, e):
        if y.ndim != 2 or y.shape != e.shape or y.shape[1] != self.s:
            raise ValueError("wrong box dimension")
        s, J, m = self.s, self.J, len(y)
        w0, b0 = self.net.layers[0]
        width = len(b0)
        n = m * width
        pre = torch.nn.functional.linear(y, w0, b0)
        for k, (w, bias) in enumerate(self.net.layers[1:]):
            g = y.new_empty(s + 2, 5, m, width)
            self.call("activate", n, 1, width, int(k == 0), pre, w0, e, g)
            post = y.new_empty(s + 2, J, m, width)
            if k == 0:
                self.call("seed", n, J, width, g, w0, post)
            else:
                self.call("chain", n, J, g, pre, post)
            del pre, g
            pre = y.new_empty(s + 2, J, m, len(bias))
            torch.mm(post[:-1].view(-1, width), w.T, out=pre[:-1].view(-1, len(bias)))
            torch.mm(
                post[-1].view(-1, width), self.abs_weights[k].T, out=pre[-1].view(-1, len(bias))
            )
            pre[0, 0].add_(bias)
            del post
        for j in range(s - 1):
            masked = torch.empty_like(pre)
            self.call("mask", m, J, j, y, e, pre, masked)
            pre = masked
        v = y.new_empty(s + 2, s, m)
        self.call("curvature", m, s, self.heat, pre, v)
        return v[0].T, v[1:-1].permute(2, 1, 0), v[-1].T

    def residual(self, x):
        if x.ndim != 2 or x.shape[1] != self.s:
            raise ValueError("wrong node dimension")
        w0, b0 = self.net.layers[0]
        width = len(b0)
        pre = torch.nn.functional.linear(x, w0, b0)
        for k, (w, bias) in enumerate(self.net.layers[1:]):
            post = x.new_empty(self.s + 2, len(x), width)
            self.call("point", len(x) * width, 1, width, self.heat, int(k == 0), pre, w0, post)
            del pre
            pre = (post.view(-1, width) @ w.T).view(self.s + 2, len(x), len(bias))
            pre[0].add_(bias)
            del post
        r = x.new_empty(len(x))
        self.call("residual", len(x), 1, self.heat, x, pre, r)
        return r

    def evaluate(self, y, e):
        """Evaluate the corrected Gauss rule with the signed moment term."""
        h, a, rho = self.curvature(y, e)
        x = y[:, None, :] + (e[:, None, :] * (1 / 3**0.5)) * self.sg
        f = self.residual(x.flatten(0, 1)).reshape(len(y), -1)
        return densities(f, self.sg, e, h, a, rho)
