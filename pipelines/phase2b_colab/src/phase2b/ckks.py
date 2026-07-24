from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import tenseal as ts

from .config import CKKSProfile


MAX_TOTAL_MODULUS_BITS_128 = {
    8192: 218,
    16384: 438,
}


@dataclass
class ContextBuild:
    context: Any | None
    metadata: dict


def _serialize_sizes(context) -> tuple[int | None, int | None]:
    secret_size = None
    public_size = None
    try:
        secret_blob = context.serialize(
            save_public_key=True,
            save_secret_key=True,
            save_galois_keys=True,
            save_relin_keys=True,
        )
        secret_size = len(secret_blob)
        public_context = ts.context_from(secret_blob)
        public_context.make_context_public()
        public_size = len(
            public_context.serialize(
                save_public_key=True,
                save_secret_key=False,
                save_galois_keys=True,
                save_relin_keys=True,
            )
        )
    except Exception:
        try:
            secret_blob = context.serialize()
            secret_size = len(secret_blob)
            public_context = ts.context_from(secret_blob)
            public_context.make_context_public()
            public_size = len(public_context.serialize())
        except Exception:
            pass
    return secret_size, public_size


def create_context(profile: CKKSProfile) -> ContextBuild:
    metadata = {
        **profile.as_dict(),
        "max_total_modulus_bits_128_reference": (
            MAX_TOTAL_MODULUS_BITS_128.get(
                profile.poly_modulus_degree
            )
        ),
        "precheck_total_bits_within_reference": (
            profile.total_modulus_bits
            <= MAX_TOTAL_MODULUS_BITS_128.get(
                profile.poly_modulus_degree, 0
            )
        ),
        "accepted_by_tenseal_default_security": False,
    }
    started = time.perf_counter()
    try:
        context = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=profile.poly_modulus_degree,
            coeff_mod_bit_sizes=list(profile.coeff_mod_bit_sizes),
        )
        context.global_scale = 2 ** profile.scale_bits
        context.generate_galois_keys()
        metadata["context_and_galois_key_seconds"] = (
            time.perf_counter() - started
        )
        metadata["accepted_by_tenseal_default_security"] = True
        secret_size, public_size = _serialize_sizes(context)
        metadata["secret_context_bytes"] = secret_size
        metadata["public_evaluation_context_bytes"] = public_size
        return ContextBuild(context, metadata)
    except Exception as exc:
        metadata["context_and_galois_key_seconds"] = (
            time.perf_counter() - started
        )
        metadata["error"] = repr(exc)
        return ContextBuild(None, metadata)
