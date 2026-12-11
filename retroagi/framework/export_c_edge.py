"""1000 Hz C99 Edge Runtime Exporter & ctypes Wrapper (zero PyTorch, zero domain imports).

Packs RetroAGI Layer 3 ``CompiledSkillPolicy`` (``.json``) and Layer 2
``OutcomeNetwork`` edge bundles (``.npz``) into flat little-endian binary blobs
consumed by ``retroagi/framework/c_edge/retroagi_edge.h``, compiles the shared
library with ``gcc -O3 -march=native -lm``, and exposes drop-in ``ctypes``
wrappers (``CSkillRunner``, ``COutcomePredictor``, ``CSafetyShield``) for
bit-exact parity verification and hard real-time 1 kHz benchmarking.
"""

import argparse
import ctypes
import json
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np

from .fast_skill import CompiledSkillPolicy
from .robot_bridge import SafetyLimits
from .vision_edge import NumPyVisionEdgeDetector

HEADER_PATH = Path(__file__).resolve().parent / "c_edge" / "retroagi_edge.h"
DEFAULT_LIB_PATH = Path(tempfile.gettempdir()) / "libretroagi_edge.so"


def pack_skill_binary(skill_or_path: Union[CompiledSkillPolicy, str, Path]) -> bytes:
    """Pack a ``CompiledSkillPolicy`` into the flat ``RAGISKL1`` C99 binary format."""
    sk = (
        skill_or_path
        if isinstance(skill_or_path, CompiledSkillPolicy)
        else CompiledSkillPolicy.load(skill_or_path)
    )
    in_dim, h1_dim = sk.w1.shape
    h2_dim = sk.w2.shape[1] if sk.w2.size else 0
    out_dim = sk.w3.shape[1]
    mode = 0 if sk.mode == "continuous" else 1
    act = 1 if sk.activation == "tanh" else 0

    parts = [
        b"RAGISKL1",
        struct.pack(
            "<iiiiiiif",
            int(in_dim),
            int(h1_dim),
            int(h2_dim),
            int(out_dim),
            int(mode),
            int(act),
            int(sk.chunk_len),
            float(sk.out_scale),
        ),
        np.ascontiguousarray(sk.x_mean, dtype="<f4").tobytes(),
        np.ascontiguousarray(sk.x_std, dtype="<f4").tobytes(),
        np.ascontiguousarray(sk.w1, dtype="<f4").tobytes(),
        np.ascontiguousarray(sk.b1, dtype="<f4").tobytes(),
    ]
    if h2_dim > 0:
        parts.append(np.ascontiguousarray(sk.w2, dtype="<f4").tobytes())
        parts.append(np.ascontiguousarray(sk.b2, dtype="<f4").tobytes())
    parts.append(np.ascontiguousarray(sk.w3, dtype="<f4").tobytes())
    parts.append(np.ascontiguousarray(sk.b3, dtype="<f4").tobytes())
    return b"".join(parts)


def pack_vision_binary(det_or_path: Union[NumPyVisionEdgeDetector, str, Path]) -> bytes:
    """Pack a ``NumPyVisionEdgeDetector`` into the flat ``RAGIVIS1`` C99 binary format."""
    det = (
        det_or_path
        if isinstance(det_or_path, NumPyVisionEdgeDetector)
        else NumPyVisionEdgeDetector.load(det_or_path)
    )
    w = det.weights
    c1_out, in_ch, _, _ = w["c1_w"].shape
    c2_out = w["c2_w"].shape[0]
    c3_out = w["c3_w"].shape[0]
    parts = [
        b"RAGIVIS1",
        struct.pack(
            "<iiiiii",
            int(det.img_size),
            int(in_ch),
            int(det.n_targets),
            int(c1_out),
            int(c2_out),
            int(c3_out),
        ),
        np.ascontiguousarray(w["c1_w"], dtype="<f4").tobytes(),
        np.ascontiguousarray(w["c1_b"], dtype="<f4").tobytes(),
        np.ascontiguousarray(w["c2_w"], dtype="<f4").tobytes(),
        np.ascontiguousarray(w["c2_b"], dtype="<f4").tobytes(),
        np.ascontiguousarray(w["c3_w"], dtype="<f4").tobytes(),
        np.ascontiguousarray(w["c3_b"], dtype="<f4").tobytes(),
        np.ascontiguousarray(w["hm_w"].reshape(det.n_targets, c3_out), dtype="<f4").tobytes(),
        np.ascontiguousarray(w["hm_b"], dtype="<f4").tobytes(),
        np.ascontiguousarray(w["pr_w"], dtype="<f4").tobytes(),
        np.ascontiguousarray(w["pr_b"], dtype="<f4").tobytes(),
    ]
    return b"".join(parts)


def pack_outcome_binary(edge_npz_path: Union[str, Path], risk_std: Optional[float] = None) -> bytes:
    """Pack an ``outcome_edge.npz`` bundle into the flat ``RAGIOUT1`` C99 binary format."""
    raw = np.load(edge_npz_path, allow_pickle=False)
    manifest = json.loads(str(raw["manifest_json"].item()))
    n_members = int(manifest["n_members"])
    eff_risk = float(manifest.get("risk_std", 0.0)) if risk_std is None else float(risk_std)

    parts = [b"RAGIOUT1", struct.pack("<if", n_members, eff_risk)]
    for mi in range(n_members):
        prefix = f"m{mi}_"
        meta = manifest["members"][mi]
        w = {k[len(prefix) :]: raw[k] for k in raw.files if k.startswith(prefix)}
        groups = meta["spec"]["groups"]
        kinds = meta["spec"]["kinds"]
        cfg = meta["config"]
        width = int(cfg["width"])
        layers = int(cfg["layers"])
        heads = int(cfg["heads"])
        norm_first = 1 if cfg.get("norm_first", False) else 0
        n_outputs = int(meta["n_outputs"])
        reads = [int(r) for r in meta["reads"]]
        has_shared = 1 if ("shared_w" in w and "shared_b" in w) else 0

        parts.append(
            struct.pack(
                "<iiiiiiii",
                width,
                layers,
                heads,
                norm_first,
                n_outputs,
                len(groups),
                len(kinds),
                has_shared,
            )
        )
        for kd in kinds:
            parts.append(
                struct.pack("<iii", int(kd["group"]), int(kd["first"]), int(kd["modifiers"]) - 1)
            )
        for g_idx, gr in enumerate(groups):
            r = reads[g_idx]
            pres = gr.get("present")
            has_p = 1 if pres is not None else 0
            p0 = int(pres[0]) if pres is not None else 0
            p1 = int(pres[1]) if pres is not None else 0
            parts.append(
                struct.pack("<iiiiii", int(gr["slots"]), r, int(gr["heads"]), has_p, p0, p1)
            )
            scale = np.ascontiguousarray(gr["scale"][:r], dtype="<f4")
            in_w = np.ascontiguousarray(w[f"in_w_{g_idx}"].T, dtype="<f4")
            in_b = np.ascontiguousarray(w[f"in_b_{g_idx}"], dtype="<f4")
            out_w = np.ascontiguousarray(w[f"out_w_{g_idx}"].T, dtype="<f4")
            out_b = np.ascontiguousarray(w[f"out_b_{g_idx}"], dtype="<f4")
            parts.extend(
                [scale.tobytes(), in_w.tobytes(), in_b.tobytes(), out_w.tobytes(), out_b.tobytes()]
            )

        parts.append(np.ascontiguousarray(w["kind_emb"], dtype="<f4").tobytes())
        if has_shared:
            parts.append(np.ascontiguousarray(w["shared_w"].reshape(-1), dtype="<f4").tobytes())
            parts.append(np.ascontiguousarray(w["shared_b"].reshape(1), dtype="<f4").tobytes())

        for li in range(layers):
            lp = f"l{li}_"
            lin1_w = np.ascontiguousarray(w[lp + "lin1_w"].T, dtype="<f4")  # [W, F]
            ffn_dim = int(lin1_w.shape[1])
            parts.append(struct.pack("<i", ffn_dim))
            for key, transpose in (
                ("in_proj_w", True),
                ("in_proj_b", False),
                ("out_proj_w", True),
                ("out_proj_b", False),
                ("lin1_w", True),
                ("lin1_b", False),
                ("lin2_w", True),
                ("lin2_b", False),
                ("n1_w", False),
                ("n1_b", False),
                ("n2_w", False),
                ("n2_b", False),
            ):
                arr = w[lp + key].T if transpose else w[lp + key]
                parts.append(np.ascontiguousarray(arr, dtype="<f4").tobytes())
    return b"".join(parts)


def compile_c_edge_library(
    out_path: Union[str, Path] = DEFAULT_LIB_PATH, force: bool = False
) -> Path:
    """Compile ``retroagi_edge.h`` into a native shared library with ``gcc -O3``."""
    out = Path(out_path)
    if out.exists() and not force and out.stat().st_mtime >= HEADER_PATH.stat().st_mtime:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    src = '#define RETROAGI_EDGE_IMPLEMENTATION\n#include "retroagi_edge.h"\n'
    with tempfile.NamedTemporaryFile("w", suffix=".c", delete=False) as tf:
        tf.write(src)
        c_file = Path(tf.name)
    try:
        subprocess.run(
            [
                "gcc",
                "-std=c99",
                "-O3",
                "-march=native",
                "-fPIC",
                "-shared",
                "-I",
                str(HEADER_PATH.parent),
                str(c_file),
                "-o",
                str(out),
                "-lm",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    finally:
        c_file.unlink(missing_ok=True)
    return out


def _load_lib(lib_path: Optional[Union[str, Path]] = None) -> ctypes.CDLL:
    so = compile_c_edge_library(lib_path or DEFAULT_LIB_PATH)
    lib = ctypes.CDLL(str(so))

    lib.ragi_skill_create.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.ragi_skill_create.restype = ctypes.c_void_p
    lib.ragi_skill_destroy.argtypes = [ctypes.c_void_p]
    lib.ragi_skill_eval.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]

    lib.ragi_outcome_create.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.ragi_outcome_create.restype = ctypes.c_void_p
    lib.ragi_outcome_destroy.argtypes = [ctypes.c_void_p]
    lib.ragi_outcome_predict.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.ragi_outcome_predict.restype = ctypes.c_int

    lib.ragi_shield_create.argtypes = [
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.ragi_shield_create.restype = ctypes.c_void_p
    lib.ragi_shield_destroy.argtypes = [ctypes.c_void_p]
    lib.ragi_shield_reset.argtypes = [ctypes.c_void_p]
    lib.ragi_shield_trigger_estop.argtypes = [ctypes.c_void_p]
    lib.ragi_shield_estop_status.argtypes = [ctypes.c_void_p]
    lib.ragi_shield_estop_status.restype = ctypes.c_int32
    lib.ragi_shield_filter.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_float),
    ]

    lib.ragi_vision_create.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.ragi_vision_create.restype = ctypes.c_void_p
    lib.ragi_vision_destroy.argtypes = [ctypes.c_void_p]
    lib.ragi_vision_eval.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.ragi_vision_eval.restype = ctypes.c_int

    lib.ragi_franka_fk.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.ragi_triangulate_two_views.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.ragi_triangulate_two_views.restype = ctypes.c_int

    lib.ragi_lifelong_create.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.ragi_lifelong_create.restype = ctypes.c_void_p
    lib.ragi_lifelong_destroy.argtypes = [ctypes.c_void_p]
    lib.ragi_lifelong_reset.argtypes = [ctypes.c_void_p]
    lib.ragi_lifelong_predict_dy.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.ragi_lifelong_observe.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.ragi_lifelong_observe.restype = ctypes.c_int32
    lib.ragi_lifelong_refit.argtypes = [ctypes.c_void_p]
    lib.ragi_lifelong_refit.restype = ctypes.c_int32
    lib.ragi_lifelong_get_refinements.argtypes = [ctypes.c_void_p]
    lib.ragi_lifelong_get_refinements.restype = ctypes.c_int32
    lib.ragi_lifelong_get_weights.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
    return lib


class CSkillRunner:
    """Zero-PyTorch native C99 ``CompiledSkillPolicy`` runner via ``ctypes``."""

    def __init__(self, skill_or_path: Union[CompiledSkillPolicy, str, Path], lib=None):
        sk = (
            skill_or_path
            if isinstance(skill_or_path, CompiledSkillPolicy)
            else CompiledSkillPolicy.load(skill_or_path)
        )
        self.in_dim = int(sk.w1.shape[0])
        self.out_dim = int(sk.w3.shape[1])
        self.mode = sk.mode
        self._lib = lib or _load_lib()
        blob = pack_skill_binary(sk)
        self._handle = self._lib.ragi_skill_create(blob, len(blob))
        if not self._handle:
            raise RuntimeError("Failed to initialize C99 ragi_skill_t")

    def reset(self) -> None:
        pass

    def act(self, x: Sequence[float]) -> np.ndarray:
        xa = np.ascontiguousarray(x, dtype=np.float32).reshape(self.in_dim)
        out = np.empty(self.out_dim, dtype=np.float32)
        self._lib.ragi_skill_eval(
            self._handle,
            xa.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return out

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.ragi_skill_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()


class COutcomePredictor:
    """Zero-PyTorch native C99 ``OutcomeNetwork`` predictor drop-in replacement."""

    def __init__(
        self,
        edge_npz_path: Union[str, Path],
        space,
        *,
        risk_std: Optional[float] = None,
        lib=None,
    ):
        self.space = space
        self._lib = lib or _load_lib()
        raw = np.load(edge_npz_path, allow_pickle=False)
        manifest = json.loads(str(raw["manifest_json"].item()))
        self._reads = tuple(int(r) for r in manifest["members"][0]["reads"])
        blob = pack_outcome_binary(edge_npz_path, risk_std=risk_std)
        self._handle = self._lib.ragi_outcome_create(blob, len(blob))
        if not self._handle:
            raise RuntimeError("Failed to initialize C99 ragi_outcome_t")

    def predict(self, state, candidates) -> np.ndarray:
        tokens, slots = self.space.tokens(state)
        flat_parts = []
        for k, tok in enumerate(tokens):
            arr = np.asarray(tok, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[None, :]
            flat_parts.append(
                np.ascontiguousarray(arr[:, : self._reads[k]], dtype=np.float32).ravel()
            )
        flat = np.ascontiguousarray(np.concatenate(flat_parts), dtype=np.float32)

        n_c = len(candidates)
        rows = np.ascontiguousarray(
            [
                (c.kind, slots.get(c.ref, -1) if c.ref is not None else -1, c.modifier)
                for c in candidates
            ],
            dtype=np.int32,
        )
        out = np.empty((n_c, 9), dtype=np.float32)
        rc = self._lib.ragi_outcome_predict(
            self._handle,
            flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n_c,
            rows.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise RuntimeError(f"ragi_outcome_predict failed with rc={rc}")
        return out

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.ragi_outcome_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()


class CSafetyShield:
    """Zero-PyTorch native C99 ``SafetyShield`` wrapper."""

    def __init__(self, limits: SafetyLimits, lib=None):
        self._lib = lib or _load_lib()
        self.dof = len(limits.u_max)
        qmin = np.ascontiguousarray(limits.q_min, dtype=np.float64)
        qmax = np.ascontiguousarray(limits.q_max, dtype=np.float64)
        qdmax = np.ascontiguousarray(limits.qd_max, dtype=np.float64)
        umax = np.ascontiguousarray(limits.u_max, dtype=np.float64)
        dumax = np.ascontiguousarray(limits.du_max, dtype=np.float64)
        has_box = 1 if (limits.xyz_min is not None and limits.xyz_max is not None) else 0
        xmin = np.ascontiguousarray(limits.xyz_min if has_box else np.zeros(3), dtype=np.float64)
        xmax = np.ascontiguousarray(limits.xyz_max if has_box else np.zeros(3), dtype=np.float64)
        self._handle = self._lib.ragi_shield_create(
            self.dof,
            qmin.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            qmax.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            qdmax.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            umax.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            dumax.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            float(limits.q_margin),
            float(limits.boundary_kd),
            1 if limits.z_min is not None else 0,
            float(limits.z_min) if limits.z_min is not None else 0.0,
            has_box,
            xmin.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            xmax.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )

    @property
    def estop_latched(self) -> bool:
        return bool(self._lib.ragi_shield_estop_status(self._handle))

    def reset(self) -> None:
        self._lib.ragi_shield_reset(self._handle)

    def trigger_estop(self) -> None:
        self._lib.ragi_shield_trigger_estop(self._handle)

    def filter(
        self,
        u_cmd: np.ndarray,
        q: np.ndarray,
        qd: np.ndarray,
        ee_pos: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        ua = np.ascontiguousarray(u_cmd, dtype=np.float32).reshape(self.dof)
        qa = np.ascontiguousarray(q, dtype=np.float64).reshape(self.dof)
        qda = np.ascontiguousarray(qd, dtype=np.float64).reshape(self.dof)
        eea = (
            np.ascontiguousarray(ee_pos, dtype=np.float64).reshape(3)
            if ee_pos is not None
            else None
        )
        out = np.empty(self.dof, dtype=np.float32)
        self._lib.ragi_shield_filter(
            self._handle,
            ua.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            qa.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            qda.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            eea.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if eea is not None else None,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return out

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.ragi_shield_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()


class CVisionRunner:
    """Zero-PyTorch native C99 ``VisionEdge`` CNN runner (3-ch RGB or 4-ch RGB-D)."""

    def __init__(self, det_or_path: Union[NumPyVisionEdgeDetector, str, Path], lib=None):
        det = (
            det_or_path
            if isinstance(det_or_path, NumPyVisionEdgeDetector)
            else NumPyVisionEdgeDetector.load(det_or_path)
        )
        self.img_size = int(det.img_size)
        self.n_targets = int(det.n_targets)
        self.in_channels = int(det.weights["c1_w"].shape[1])
        self.target_names = tuple(det.target_names)
        self._lib = lib or _load_lib()
        blob = pack_vision_binary(det)
        self._handle = self._lib.ragi_vision_create(blob, len(blob))
        if not self._handle:
            raise RuntimeError("Failed to initialize C99 ragi_vision_t")

    def predict(
        self, rgb: np.ndarray, depth: Optional[np.ndarray] = None
    ) -> tuple[np.ndarray, np.ndarray]:
        rgb_u8 = np.ascontiguousarray(rgb, dtype=np.uint8)
        h, w = rgb_u8.shape[:2]
        if depth is not None:
            dep_f32 = np.ascontiguousarray(depth, dtype=np.float32)
            dep_ptr = dep_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        else:
            dep_ptr = None
        uv = np.empty((self.n_targets, 2), dtype=np.float32)
        pres = np.empty(self.n_targets, dtype=np.float32)
        rc = self._lib.ragi_vision_eval(
            self._handle,
            rgb_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            dep_ptr,
            int(h),
            int(w),
            uv.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            pres.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise RuntimeError(f"ragi_vision_eval failed with rc={rc}")
        return uv.astype(np.float64), pres.astype(np.float64)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.ragi_vision_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()


def c_franka_fk(q: Sequence[float], lib=None) -> np.ndarray:
    """Evaluate analytical 7-DOF Franka FK via compiled C99 ``ragi_franka_fk``."""
    cl = lib or _load_lib()
    qa = np.ascontiguousarray(q, dtype=np.float64).reshape(7)
    out = np.empty(3, dtype=np.float64)
    cl.ragi_franka_fk(
        qa.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return out


def c_triangulate_two_views(
    uv1: Sequence[float],
    cam1: tuple[np.ndarray, np.ndarray, np.ndarray],
    uv2: Sequence[float],
    cam2: tuple[np.ndarray, np.ndarray, np.ndarray],
    lib=None,
) -> np.ndarray:
    """Evaluate exact two-view 3D ray triangulation via compiled C99 ``ragi_triangulate_two_views``."""
    cl = lib or _load_lib()
    K1 = np.ascontiguousarray(cam1[0], dtype=np.float64).reshape(9)
    p1 = np.ascontiguousarray(cam1[1], dtype=np.float64).reshape(3)
    R1 = np.ascontiguousarray(cam1[2], dtype=np.float64).reshape(9)
    K2 = np.ascontiguousarray(cam2[0], dtype=np.float64).reshape(9)
    p2 = np.ascontiguousarray(cam2[1], dtype=np.float64).reshape(3)
    R2 = np.ascontiguousarray(cam2[2], dtype=np.float64).reshape(9)
    out = np.empty(3, dtype=np.float64)
    rc = cl.ragi_triangulate_two_views(
        float(uv1[0]),
        float(uv1[1]),
        K1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        p1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        R1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        float(uv2[0]),
        float(uv2[1]),
        K2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        p2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        R2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if rc != 0:
        raise RuntimeError(f"ragi_triangulate_two_views failed with rc={rc}")
    return out


class CLifelongAdapter:
    """Zero-PyTorch native C99 online surprise-triggered ridge-ODE refiner
    wrapping ``ragi_lifelong_t`` (zero malloc in hot observe/refit/predict loops)."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        *,
        cap: int = 96,
        window: int = 12,
        min_buffer: int = 20,
        baseline_err: float = 0.02,
        threshold_ratio: float = 1.6,
        ridge: float = 1e-3,
        prior_weight: float = 0.05,
        cooldown: int = 25,
        w_prior: Optional[np.ndarray] = None,
        lib=None,
    ):
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.feat_dim = self.obs_dim + self.act_dim + 1
        self._lib = lib or _load_lib()
        wp = (
            np.ascontiguousarray(w_prior, dtype=np.float64).reshape(self.feat_dim, self.obs_dim)
            if w_prior is not None
            else None
        )
        self._handle = self._lib.ragi_lifelong_create(
            self.obs_dim,
            self.act_dim,
            int(cap),
            int(window),
            int(min_buffer),
            float(baseline_err),
            float(threshold_ratio),
            float(ridge),
            float(prior_weight),
            int(cooldown),
            wp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if wp is not None else None,
        )
        if not self._handle:
            raise RuntimeError("Failed to initialize C99 ragi_lifelong_t")

    @property
    def refinements(self) -> int:
        return int(self._lib.ragi_lifelong_get_refinements(self._handle))

    def reset(self) -> None:
        self._lib.ragi_lifelong_reset(self._handle)

    def predict_dy(self, obs: np.ndarray, u: np.ndarray) -> np.ndarray:
        oa = np.ascontiguousarray(obs, dtype=np.float64).reshape(self.obs_dim)
        ua = np.ascontiguousarray(u, dtype=np.float64).reshape(self.act_dim)
        out = np.empty(self.obs_dim, dtype=np.float64)
        self._lib.ragi_lifelong_predict_dy(
            self._handle,
            oa.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ua.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return out

    def observe(
        self, obs: np.ndarray, u: np.ndarray, next_obs: np.ndarray
    ) -> tuple[bool, float, float]:
        oa = np.ascontiguousarray(obs, dtype=np.float64).reshape(self.obs_dim)
        ua = np.ascontiguousarray(u, dtype=np.float64).reshape(self.act_dim)
        na = np.ascontiguousarray(next_obs, dtype=np.float64).reshape(self.obs_dim)
        se = ctypes.c_double(0.0)
        we = ctypes.c_double(0.0)
        refined = self._lib.ragi_lifelong_observe(
            self._handle,
            oa.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ua.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            na.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(se),
            ctypes.byref(we),
        )
        return bool(refined), float(se.value), float(we.value)

    def refit(self) -> bool:
        return int(self._lib.ragi_lifelong_refit(self._handle)) == 0

    def weights(self) -> np.ndarray:
        out = np.empty((self.feat_dim, self.obs_dim), dtype=np.float64)
        self._lib.ragi_lifelong_get_weights(
            self._handle, out.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        )
        return out

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.ragi_lifelong_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Export RetroAGI models to C99 1 kHz binary blobs")
    parser.add_argument("--outcome-npz", type=Path, required=True)
    parser.add_argument("--skill-json", type=Path, required=True)
    parser.add_argument("--vision-npz", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_bin = args.out_dir / "outcome_c99.bin"
    sk_bin = args.out_dir / "skill_c99.bin"
    out_bin.write_bytes(pack_outcome_binary(args.outcome_npz))
    sk_bin.write_bytes(pack_skill_binary(args.skill_json))
    vis_msg = ""
    if args.vision_npz is not None:
        from .vision_edge import DualViewVisionEdgeBundle

        bundle = DualViewVisionEdgeBundle.load(args.vision_npz)
        vf = args.out_dir / "vision_front_c99.bin"
        vs = args.out_dir / "vision_side_c99.bin"
        vf.write_bytes(pack_vision_binary(bundle.front))
        vs.write_bytes(pack_vision_binary(bundle.side))
        vis_msg = (
            f" | vision_front={vf.stat().st_size/1024:.1f}KB"
            f" | vision_side={vs.stat().st_size/1024:.1f}KB"
        )
    t0 = time.perf_counter()
    so = compile_c_edge_library(args.out_dir / "libretroagi_edge.so", force=True)
    print(
        f"Exported C99 edge bundle -> {args.out_dir} ({time.perf_counter()-t0:.2f}s) | "
        f"outcome={out_bin.stat().st_size/1024:.1f}KB | skill={sk_bin.stat().st_size/1024:.1f}KB"
        f"{vis_msg} | so={so.name}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
