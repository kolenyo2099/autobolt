"""Runs one of the compressed ONNX image models on an Apple graphics chip (MLX), so that the areas are taught on
exactly the weights the browser uses. Only the operations these exports contain are covered.

    v = Model("vision_q4.onnx")(pixels)      # pixels: float32 (n, 3, size, size), result: float32 (n, dim)
"""
import mlx.core as mx
import numpy as np
import onnx
from onnx import numpy_helper


def _dense(q, scales, zero, rows, cols, block, bits=4):
    """4-bit or 8-bit blocks back to the numbers they stand for."""
    if bits == 8:
        assert zero is None
        return ((q.reshape(rows, -1, block).astype("f4") - 128) * scales.reshape(rows, -1, 1)).reshape(rows, -1)[:, :cols]
    q = q.reshape(rows, -1, block // 2)
    n = np.empty((*q.shape[:2], block), "f4")
    n[..., 0::2], n[..., 1::2] = q & 15, q >> 4
    if zero is None:
        n -= 8
    else:
        z = np.stack([zero & 15, zero >> 4], -1).reshape(rows, -1)[:, : q.shape[1]]
        n -= z[..., None]
    return (n * scales.reshape(rows, -1, 1)).reshape(rows, -1)[:, :cols]


# half precision on the graphics chip; on a processor it would only be slower
FINE = mx.float16 if mx.default_device() == mx.Device(mx.gpu) else mx.float32


class Model:
    def __init__(self, path, output=("image_embeds", "pooler_output")):
        g = onnx.load(path).graph
        const = {t.name: numpy_helper.to_array(t) for t in g.initializer}
        self.nodes, self.heavy, self.const = [], {}, {}
        for n in g.node:
            a = {x.name: onnx.helper.get_attribute_value(x) for x in n.attribute}
            if n.op_type == "Constant":
                const[n.output[0]] = numpy_helper.to_array(a["value"])
                continue
            if n.op_type == "MatMulNBits":
                i = list(n.input)
                w = _dense(const.pop(i[1]), const.pop(i[2]), const.pop(i[3]) if len(i) > 3 and i[3] else None, a["N"], a["K"], a["block_size"], a["bits"])
                self.heavy[n.output[0]] = mx.array(w.T).astype(FINE)
                self.nodes.append(("Dense", [i[0], n.output[0]], list(n.output), a))
                continue
            self.nodes.append((n.op_type, list(n.input), list(n.output), a))
        for k, v in const.items():
            self.const[k] = mx.array(v.astype("f4")) if v.dtype.kind == "f" else v
        self.input = g.input[0].name
        outs = [o.name for o in g.output]
        self.output = next(o for o in output if o in outs)
        need, keep = {self.output}, []
        for node in reversed(self.nodes):  # leave out what the wanted output does not need
            if any(o in need for o in node[2]):
                keep.append(node)
                need.update(node[1])
        self.nodes = keep[::-1]
        self._run = mx.compile(self._graph)

    def __call__(self, pixels):
        out = self._run(mx.array(pixels))
        mx.eval(out)
        return np.array(out).reshape(len(pixels), -1)

    def _graph(self, x):
        v = dict(self.const)
        v[self.input] = x
        for op, i, o, a in self.nodes:
            if op == "Dense":
                v[o[0]] = (v[i[0]].astype(FINE) @ self.heavy[i[1]]).astype(mx.float32)
                continue
            y = [v[k] if k else None for k in i]
            plain = all(isinstance(k, np.ndarray) or k is None for k in y)
            r = np.asarray(_shape_op(op, y, a)) if plain else _op(op, y, a)
            for k, name in zip(r if isinstance(r, list) else [r], o):
                v[name] = k
        return v[self.output]


def _ints(x):
    return [int(k) for k in np.asarray(x).reshape(-1)]


def _shape_op(op, y, a):
    """Sizes and positions: small whole numbers, worked out with numpy."""
    if op == "Gather":
        return np.take(y[0], y[1], axis=a.get("axis", 0))
    if op == "Unsqueeze":
        return np.expand_dims(y[0], tuple(a.get("axes") or _ints(y[1])))
    if op == "Squeeze":
        return np.squeeze(y[0], tuple(a.get("axes") or _ints(y[1])))
    if op == "Concat":
        return np.concatenate(y, a["axis"])
    if op == "Reshape":
        return np.reshape(y[0], _ints(y[1]))
    if op == "Equal":
        return y[0] == y[1]
    if op == "Where":
        return np.where(*y)
    if op == "Mul":
        return y[0] * y[1]
    if op == "Slice":
        return y[0][_slices(y[0].ndim, y)]
    raise NotImplementedError(op)


def _slices(ndim, y):
    s = [slice(None)] * ndim
    axes = _ints(y[3]) if len(y) > 3 and y[3] is not None else range(len(_ints(y[1])))
    steps = _ints(y[4]) if len(y) > 4 and y[4] is not None else [1] * len(_ints(y[1]))
    for ax, b, e, st in zip(axes, _ints(y[1]), _ints(y[2]), steps):
        s[ax] = slice(b, None if e > 2**31 else e, st)
    return tuple(s)


def _op(op, y, a):
    x = y[0]
    if op == "Add":
        return x + y[1]
    if op == "Sub":
        return x - y[1]
    if op == "Mul":
        return x * y[1]
    if op == "Div":
        return x / y[1]
    if op == "Pow":
        return mx.square(x) if float(np.asarray(y[1]).reshape(-1)[0]) == 2 else mx.power(x, y[1])
    if op == "Sqrt":
        return mx.sqrt(x)
    if op == "Tanh":
        return mx.tanh(x)
    if op == "Sigmoid":
        return mx.sigmoid(x)
    if op == "Erf":
        return mx.erf(x)
    if op == "Softmax":
        return mx.softmax(x, axis=a.get("axis", -1))
    if op in ("ReduceMean", "ReduceSum"):
        axes = a.get("axes") or (_ints(y[1]) if len(y) > 1 and y[1] is not None else None)
        return (mx.mean if op == "ReduceMean" else mx.sum)(x, axis=tuple(axes), keepdims=bool(a.get("keepdims", 1)))
    if op == "MatMul":
        return (x.astype(FINE) @ y[1].astype(FINE)).astype(mx.float32)
    if op == "Gemm":
        r = (x.T if a.get("transA") else x) @ (y[1].T if a.get("transB") else y[1]) * a.get("alpha", 1.0)
        return r + a.get("beta", 1.0) * y[2] if len(y) > 2 else r
    if op == "Conv":
        assert not any(a.get("pads", [0])) and a.get("group", 1) == 1
        r = mx.conv2d(x.transpose(0, 2, 3, 1), y[1].transpose(0, 2, 3, 1), stride=tuple(a["strides"])).transpose(0, 3, 1, 2)
        return r + y[2].reshape(1, -1, 1, 1) if len(y) > 2 else r
    if op == "Shape":
        return np.array(x.shape, "i8")
    if op == "Reshape":
        to = _ints(y[1])
        return mx.reshape(x, [x.shape[k] if d == 0 else d for k, d in enumerate(to)])
    if op == "Transpose":
        return mx.transpose(x, a["perm"])
    if op == "Unsqueeze":
        for ax in sorted(a.get("axes") or _ints(y[1])):
            x = mx.expand_dims(x, ax)
        return x
    if op == "Squeeze":
        return mx.squeeze(x, tuple(a.get("axes") or _ints(y[1])))
    if op == "Concat":
        return mx.concatenate([mx.array(k) if isinstance(k, np.ndarray) else k for k in y], a["axis"])
    if op == "Expand":
        return mx.broadcast_to(x, np.broadcast_shapes(tuple(x.shape), tuple(_ints(y[1]))))
    if op == "Tile":
        return mx.tile(x, _ints(y[1]))
    if op == "Gather":
        k = np.asarray(y[1])
        return mx.take(x, int(k) if k.ndim == 0 else mx.array(k), axis=a.get("axis", 0))
    if op == "Slice":
        return x[_slices(x.ndim, y)]
    raise NotImplementedError(op)
