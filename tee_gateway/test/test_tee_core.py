"""
Tests for core TEE server functionality.

Covers the components that make the TEE gateway trustworthy:
  - TEEKeyManager: RSA-2048 key generation, tee_id derivation, RSA-PSS signing
  - compute_tee_msg_hash: on-chain-compatible keccak256 hash
  - model_registry: provider routing and per-token pricing
  - llm_backend.convert_messages: OpenAI-format → LangChain message conversion

None of these tests require a running server, API keys, or nitriding.
"""

import base64
import json
import unittest
from decimal import Decimal
from typing import Optional
from unittest import mock

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding
from eth_hash.auto import keccak

from tee_gateway import ohttp
from tee_gateway.config import ProviderConfig
from tee_gateway.llm_backend import (
    AttachmentValidationError,
    build_request_options,
    canonical_user_content,
    conversation_cache_key,
    convert_messages,
    get_model_capabilities,
    get_provider_config,
    set_provider_config,
    validate_attachments,
)
from tee_gateway.model_registry import SupportedModel, get_model_config, get_rate_card
from tee_gateway.providers.anthropic_provider import (
    build_anthropic_payload,
    extract_anthropic_usage,
    stream as stream_anthropic,
)
from tee_gateway.providers.google_provider import (
    build_google_request,
    extract_google_usage,
)
from tee_gateway.providers.openai_compat import (
    build_chat_payload,
    build_responses_payload,
    extract_openai_usage,
)
from tee_gateway.tee_manager import (
    TEEKeyManager,
    compute_ohttp_config_hash,
    compute_tee_msg_hash,
)


# ---------------------------------------------------------------------------
# TEEKeyManager
# ---------------------------------------------------------------------------


class TestTEEKeyManager(unittest.TestCase):
    """RSA key generation and signing are the core TEE trust primitive.

    register=False skips the nitriding network call so the tests are
    fully self-contained with no external dependencies.
    """

    def setUp(self):
        self.tee = TEEKeyManager(register=False)

    # --- Key generation ---

    def test_rsa_key_pair_generated(self):
        self.assertIsNotNone(self.tee.private_key)
        self.assertIsNotNone(self.tee.public_key)

    def test_public_key_pem_format(self):
        pem = self.tee.get_public_key()
        self.assertIn("-----BEGIN PUBLIC KEY-----", pem)
        self.assertIn("-----END PUBLIC KEY-----", pem)

    # --- tee_id derivation ---

    def test_tee_id_is_64_hex_chars(self):
        """tee_id is the hex-encoded 32-byte keccak256 hash."""
        tee_id = self.tee.get_tee_id()
        self.assertEqual(len(tee_id), 64)
        int(tee_id, 16)  # raises ValueError if not valid hex

    def test_tee_id_matches_keccak256_of_der_public_key(self):
        """tee_id = keccak256(DER public key) — must match the on-chain derivation.

        External verifiers (and the smart contract) compute the tee_id by:
          1. Stripping PEM headers and base64-decoding the body to get the DER bytes.
          2. keccak256-hashing those bytes.
        This test confirms the server uses exactly the same derivation.
        """
        pem = self.tee.get_public_key()
        der = base64.b64decode("".join(pem.strip().splitlines()[1:-1]))
        expected = keccak(der).hex()
        self.assertEqual(self.tee.get_tee_id(), expected)

    # --- Wallet address ---

    def test_wallet_address_is_valid_ethereum(self):
        addr = self.tee.get_wallet_address()
        self.assertTrue(addr.startswith("0x"), f"Expected 0x prefix, got {addr!r}")
        self.assertEqual(len(addr), 42, f"Expected 42-char address, got {len(addr)}")

    # --- RSA-PSS signing ---

    def test_sign_data_returns_base64(self):
        sig = self.tee.sign_data(b"hello")
        decoded = base64.b64decode(sig)  # raises if not valid base64
        self.assertGreater(len(decoded), 0)

    def test_signature_verifies_against_public_key(self):
        """The signature produced by sign_data must pass RSA-PSS verification.

        This is the same verification a client would perform after receiving a
        signed response. Salt length is fixed at 32 bytes (SHA-256 digest size)
        to match the on-chain verifier's expectations.
        """
        data = b"test payload for signing"
        sig_b64 = self.tee.sign_data(data)
        sig = base64.b64decode(sig_b64)
        # Raises cryptography.exceptions.InvalidSignature on failure
        self.tee.public_key.verify(
            sig,
            data,
            padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=32),
            hashes.SHA256(),
        )

    def test_wrong_data_fails_signature_verification(self):
        """A signature over one payload must not verify against a different payload."""
        from cryptography.exceptions import InvalidSignature

        sig = base64.b64decode(self.tee.sign_data(b"correct data"))
        with self.assertRaises(InvalidSignature):
            self.tee.public_key.verify(
                sig,
                b"tampered data",
                padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=32),
                hashes.SHA256(),
            )

    def test_pss_salt_is_random_so_signatures_differ(self):
        """RSA-PSS uses a random salt, so signing the same message twice yields
        different ciphertext — but both must verify successfully."""
        sig1 = base64.b64decode(self.tee.sign_data(b"same msg"))
        sig2 = base64.b64decode(self.tee.sign_data(b"same msg"))
        self.assertNotEqual(
            sig1, sig2, "PSS salt should make signatures non-deterministic"
        )
        for sig in (sig1, sig2):
            self.tee.public_key.verify(
                sig,
                b"same msg",
                padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=32),
                hashes.SHA256(),
            )

    # --- Attestation document ---

    def test_attestation_document_has_required_fields(self):
        doc = self.tee.get_attestation_document()
        for field in (
            "public_key",
            "tee_id",
            "wallet_address",
            "timestamp",
            "enclave_info",
        ):
            self.assertIn(field, doc, f"Missing required attestation field: {field!r}")

    def test_attestation_document_tee_id_has_0x_prefix(self):
        doc = self.tee.get_attestation_document()
        self.assertTrue(doc["tee_id"].startswith("0x"))

    def test_attestation_document_platform_is_aws_nitro(self):
        doc = self.tee.get_attestation_document()
        self.assertEqual(doc["enclave_info"]["platform"], "aws-nitro")

    # --- Instance isolation ---

    def test_two_managers_have_distinct_keys_and_tee_ids(self):
        """Each TEEKeyManager instance generates its own independent key pair."""
        other = TEEKeyManager(register=False)
        self.assertNotEqual(self.tee.get_tee_id(), other.get_tee_id())
        self.assertNotEqual(self.tee.get_wallet_address(), other.get_wallet_address())
        self.assertNotEqual(self.tee.get_public_key(), other.get_public_key())


# ---------------------------------------------------------------------------
# compute_tee_msg_hash
# ---------------------------------------------------------------------------


class TestComputeTEEMsgHash(unittest.TestCase):
    """The message hash links the request, response, and timestamp together.

    It must match the on-chain verifier's computation:
      keccak256(keccak256(request_bytes) || keccak256(response_bytes) || timestamp_uint256)
    """

    def _hash(self, req=b"request", resp="response", ts=1_000_000):
        return compute_tee_msg_hash(req, resp, ts)

    def test_returns_32_byte_hash(self):
        msg_hash, _, _ = self._hash()
        self.assertIsInstance(msg_hash, bytes)
        self.assertEqual(len(msg_hash), 32)

    def test_input_and_output_hashes_are_hex_strings(self):
        _, inp_hex, out_hex = self._hash()
        self.assertEqual(len(inp_hex), 64)
        self.assertEqual(len(out_hex), 64)
        int(inp_hex, 16)  # valid hex
        int(out_hex, 16)

    def test_deterministic_for_same_inputs(self):
        h1, _, _ = self._hash()
        h2, _, _ = self._hash()
        self.assertEqual(h1, h2)

    def test_different_request_bytes_change_hash(self):
        h1, _, _ = compute_tee_msg_hash(b"request_A", "response", 1000)
        h2, _, _ = compute_tee_msg_hash(b"request_B", "response", 1000)
        self.assertNotEqual(h1, h2)

    def test_different_response_changes_hash(self):
        h1, _, _ = compute_tee_msg_hash(b"request", "response_A", 1000)
        h2, _, _ = compute_tee_msg_hash(b"request", "response_B", 1000)
        self.assertNotEqual(h1, h2)

    def test_different_timestamp_changes_hash(self):
        h1, _, _ = compute_tee_msg_hash(b"request", "response", 1000)
        h2, _, _ = compute_tee_msg_hash(b"request", "response", 1001)
        self.assertNotEqual(h1, h2)

    def test_input_hash_matches_keccak256_of_request(self):
        """The intermediate input_hash must equal keccak256(request_bytes)."""
        req = b"my request payload"
        _, inp_hex, _ = compute_tee_msg_hash(req, "response", 999)
        self.assertEqual(inp_hex, keccak(req).hex())

    def test_output_hash_matches_keccak256_of_response(self):
        """The intermediate output_hash must equal keccak256(response_bytes)."""
        resp = "my response text"
        _, _, out_hex = compute_tee_msg_hash(b"request", resp, 999)
        self.assertEqual(out_hex, keccak(resp.encode("utf-8")).hex())


# ---------------------------------------------------------------------------
# compute_ohttp_config_hash — must byte-match TEERegistryV2.computeOHTTPConfigHash
# ---------------------------------------------------------------------------


class TestComputeOHTTPConfigHash(unittest.TestCase):
    """The OHTTP config hash binds the enclave's HPKE key to its attested RSA
    signing key. The signature returned by get_signed_hpke_config covers this
    hash, so it MUST be computed exactly the way the on-chain
    TEERegistryV2.computeOHTTPConfigHash does — otherwise every signature
    silently fails verification on-chain.

    The layout (EIP-712 style, every field a 32-byte word):
      keccak256(
          keccak256("OPENGRADIENT_TEE_OHTTP_CONFIG_V1")  // domain
          || tee_id                                       // bytes32
          || uint256(key_id) || uint256(kem_id)
          || uint256(kdf_id) || uint256(aead_id)
          || keccak256(public_key)                        // bytes32
          || keccak256(key_config)                        // bytes32
      )
    """

    # Deterministic, non-random vectors so the golden hash below is stable.
    TEE_ID = bytes(range(32))
    PUBLIC_KEY = b"\x02" * 32
    KEY_CONFIG = ohttp.key_config(PUBLIC_KEY)

    def _hash(self):
        return compute_ohttp_config_hash(
            self.TEE_ID,
            ohttp.KEY_CONFIG_ID,
            ohttp.KEM_ID_X25519,
            ohttp.KDF_ID_HKDF_SHA256,
            ohttp.AEAD_ID_CHACHA20_POLY1305,
            self.PUBLIC_KEY,
            self.KEY_CONFIG,
        )

    def test_golden_vector(self):
        """Frozen expected hash for the fixed vectors above.

        IMPORTANT: this value must equal the output of
        TEERegistryV2.computeOHTTPConfigHash for the same inputs. If this test
        fails after an intentional encoding change, regenerate it from the
        deployed contract (do NOT just paste the new Python output) — the whole
        point is to catch off-chain/on-chain divergence.
        """
        expected = "f2a783a780198b72145ce4f4824c3de4993975e17ee8df1e59f3b5dd78a0f1d9"
        self.assertEqual(self._hash().hex(), expected)

    def test_matches_independent_reconstruction(self):
        """Re-derive the layout independently from the implementation, so a
        change to either side of the encoding is caught even if someone also
        updates the golden vector."""

        def word(v):
            return v.to_bytes(32, "big")

        domain = keccak(b"OPENGRADIENT_TEE_OHTTP_CONFIG_V1")
        expected = keccak(
            domain
            + self.TEE_ID
            + word(ohttp.KEY_CONFIG_ID)
            + word(ohttp.KEM_ID_X25519)
            + word(ohttp.KDF_ID_HKDF_SHA256)
            + word(ohttp.AEAD_ID_CHACHA20_POLY1305)
            + keccak(self.PUBLIC_KEY)
            + keccak(self.KEY_CONFIG)
        )
        self.assertEqual(self._hash(), expected)

    def test_returns_32_bytes(self):
        self.assertEqual(len(self._hash()), 32)

    def test_rejects_wrong_length_tee_id(self):
        with self.assertRaises(ValueError):
            compute_ohttp_config_hash(
                b"\x00" * 31,  # not 32 bytes
                ohttp.KEY_CONFIG_ID,
                ohttp.KEM_ID_X25519,
                ohttp.KDF_ID_HKDF_SHA256,
                ohttp.AEAD_ID_CHACHA20_POLY1305,
                self.PUBLIC_KEY,
                self.KEY_CONFIG,
            )

    def test_each_field_affects_the_hash(self):
        """Flipping any single field must change the digest — confirms no field
        is dropped from the preimage."""
        base = self._hash()
        variants = [
            (
                bytes(reversed(self.TEE_ID)),
                ohttp.KEY_CONFIG_ID,
                ohttp.KEM_ID_X25519,
                ohttp.KDF_ID_HKDF_SHA256,
                ohttp.AEAD_ID_CHACHA20_POLY1305,
                self.PUBLIC_KEY,
                self.KEY_CONFIG,
            ),
            (
                self.TEE_ID,
                ohttp.KEY_CONFIG_ID + 1,
                ohttp.KEM_ID_X25519,
                ohttp.KDF_ID_HKDF_SHA256,
                ohttp.AEAD_ID_CHACHA20_POLY1305,
                self.PUBLIC_KEY,
                self.KEY_CONFIG,
            ),
            (
                self.TEE_ID,
                ohttp.KEY_CONFIG_ID,
                ohttp.KEM_ID_X25519 + 1,
                ohttp.KDF_ID_HKDF_SHA256,
                ohttp.AEAD_ID_CHACHA20_POLY1305,
                self.PUBLIC_KEY,
                self.KEY_CONFIG,
            ),
            (
                self.TEE_ID,
                ohttp.KEY_CONFIG_ID,
                ohttp.KEM_ID_X25519,
                ohttp.KDF_ID_HKDF_SHA256 + 1,
                ohttp.AEAD_ID_CHACHA20_POLY1305,
                self.PUBLIC_KEY,
                self.KEY_CONFIG,
            ),
            (
                self.TEE_ID,
                ohttp.KEY_CONFIG_ID,
                ohttp.KEM_ID_X25519,
                ohttp.KDF_ID_HKDF_SHA256,
                ohttp.AEAD_ID_CHACHA20_POLY1305 + 1,
                self.PUBLIC_KEY,
                self.KEY_CONFIG,
            ),
            (
                self.TEE_ID,
                ohttp.KEY_CONFIG_ID,
                ohttp.KEM_ID_X25519,
                ohttp.KDF_ID_HKDF_SHA256,
                ohttp.AEAD_ID_CHACHA20_POLY1305,
                b"\x03" * 32,
                self.KEY_CONFIG,
            ),
            (
                self.TEE_ID,
                ohttp.KEY_CONFIG_ID,
                ohttp.KEM_ID_X25519,
                ohttp.KDF_ID_HKDF_SHA256,
                ohttp.AEAD_ID_CHACHA20_POLY1305,
                self.PUBLIC_KEY,
                self.KEY_CONFIG + b"\x00",
            ),
        ]
        for v in variants:
            self.assertNotEqual(compute_ohttp_config_hash(*v), base)


class TestSignedHPKEConfig(unittest.TestCase):
    """get_signed_hpke_config must return a signature that verifies against the
    enclave's attested RSA key over the OHTTP config hash — this is the binding
    a relay/registry relies on now that the HPKE key is no longer in the
    nitriding attestation transcript."""

    def setUp(self):
        self.tee = TEEKeyManager(register=False)

    def test_signature_verifies_over_config_hash(self):
        cfg = self.tee.get_signed_hpke_config()

        # Recompute the hash the same way an off-chain verifier would.
        config_hash = compute_ohttp_config_hash(
            bytes.fromhex(self.tee.tee_id),
            cfg["key_id"],
            cfg["kem_id"],
            cfg["kdf_id"],
            cfg["aead_id"],
            bytes.fromhex(cfg["public_key"]),
            base64.b64decode(cfg["key_config"]),
        )
        self.assertEqual(cfg["signature_hash"], f"0x{config_hash.hex()}")

        # The signature must verify against the attested signing key.
        self.tee.public_key.verify(
            base64.b64decode(cfg["signature"]),
            config_hash,
            padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=32),
            hashes.SHA256(),
        )

    def test_tee_id_field_has_0x_prefix(self):
        cfg = self.tee.get_signed_hpke_config()
        self.assertEqual(cfg["tee_id"], f"0x{self.tee.tee_id}")


# ---------------------------------------------------------------------------
# model_registry
# ---------------------------------------------------------------------------


class TestModelRegistry(unittest.TestCase):
    """Model routing is the gateway's core value: it maps user-facing names to
    the right provider and determines per-token pricing for x402 payments."""

    def test_all_four_providers_reachable(self):
        providers = {
            get_model_config("gpt-4.1").provider,
            get_model_config("claude-sonnet-4-5").provider,
            get_model_config("gemini-2.5-flash").provider,
            get_model_config("grok-4").provider,
        }
        self.assertEqual(providers, {"openai", "anthropic", "google", "x-ai"})

    def test_openai_model_lookup(self):
        cfg = get_model_config("gpt-4.1")
        self.assertEqual(cfg.provider, "openai")
        self.assertIsNotNone(cfg.api_name)

    def test_anthropic_model_lookup(self):
        cfg = get_model_config("claude-sonnet-4-5")
        self.assertEqual(cfg.provider, "anthropic")

    def test_google_model_lookup(self):
        cfg = get_model_config("gemini-2.5-flash")
        self.assertEqual(cfg.provider, "google")

    def test_xai_model_lookup(self):
        cfg = get_model_config("grok-4")
        self.assertEqual(cfg.provider, "x-ai")

    def test_unknown_model_raises_value_error(self):
        with self.assertRaises(ValueError):
            get_model_config("definitely-not-a-real-model-xyz")

    def test_pricing_values_are_positive(self):
        cfg = get_model_config("gpt-4.1")
        self.assertGreater(cfg.input_price_usd, 0)
        self.assertGreater(cfg.output_price_usd, 0)

    def test_get_rate_card_structure(self):
        rates = get_rate_card("claude-sonnet-4-5")
        self.assertIn("input", rates)
        self.assertIn("output", rates)
        self.assertGreater(rates["input"], 0)
        self.assertGreater(rates["output"], 0)

    def test_model_alias_and_dated_name_resolve_identically(self):
        """Short alias and full dated name must route to the same provider and api_name."""
        cfg_short = get_model_config("gpt-4.1")
        cfg_dated = get_model_config("gpt-4.1-2025-04-14")
        self.assertEqual(cfg_short.provider, cfg_dated.provider)
        self.assertEqual(cfg_short.api_name, cfg_dated.api_name)

    def test_models_with_force_temperature_have_positive_value(self):
        """Any model that forces a temperature must set it to a positive float.
        We don't pin the exact value — just confirm the field is plausible if set."""
        cfg = get_model_config("o4-mini")
        if cfg.force_temperature is not None:
            self.assertGreater(cfg.force_temperature, 0)


# ---------------------------------------------------------------------------
# llm_backend.convert_messages
# ---------------------------------------------------------------------------


class TestConvertMessages(unittest.TestCase):
    """convert_messages normalizes OpenAI-format message dicts into plain
    provider-neutral message dicts consumed by each provider adapter."""

    def test_user_message(self):
        result = convert_messages([{"role": "user", "content": "Hello"}])
        self.assertEqual(result[0], {"role": "user", "content": "Hello"})

    def test_system_message(self):
        result = convert_messages([{"role": "system", "content": "Be concise"}])
        self.assertEqual(result[0], {"role": "system", "content": "Be concise"})

    def test_assistant_message(self):
        result = convert_messages([{"role": "assistant", "content": "Sure!"}])
        self.assertEqual(result[0], {"role": "assistant", "content": "Sure!"})

    def test_tool_result_message(self):
        result = convert_messages(
            [
                {
                    "role": "tool",
                    "content": '{"temperature": 72}',
                    "tool_call_id": "call_abc123",
                }
            ]
        )
        self.assertEqual(
            result[0],
            {
                "role": "tool",
                "content": '{"temperature": 72}',
                "tool_call_id": "call_abc123",
            },
        )

    def test_assistant_message_with_tool_calls(self):
        """Tool calls are normalized to OpenAI wire shape with JSON-encoded arguments."""
        result = convert_messages(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": '{"location": "San Francisco"}',
                            },
                        }
                    ],
                }
            ]
        )
        self.assertEqual(result[0]["role"], "assistant")
        self.assertEqual(len(result[0]["tool_calls"]), 1)
        tc = result[0]["tool_calls"][0]
        self.assertEqual(tc["id"], "call_1")
        self.assertEqual(tc["type"], "function")
        self.assertEqual(tc["function"]["name"], "get_weather")
        self.assertEqual(
            json.loads(tc["function"]["arguments"]), {"location": "San Francisco"}
        )

    def test_multi_turn_order_preserved(self):
        msgs = [
            {"role": "system", "content": "System prompt"},
            {"role": "user", "content": "User question"},
            {"role": "assistant", "content": "Assistant reply"},
        ]
        result = convert_messages(msgs)
        self.assertEqual(len(result), 3)
        self.assertEqual([m["role"] for m in result], ["system", "user", "assistant"])

    def test_user_content_text_parts_passthrough(self):
        """A list of text parts is passed through unchanged for the provider."""
        result = convert_messages(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Hello "},
                        {"type": "text", "text": "world"},
                    ],
                }
            ]
        )
        self.assertEqual(
            result[0]["content"],
            [
                {"type": "text", "text": "Hello "},
                {"type": "text", "text": "world"},
            ],
        )

    def test_empty_user_content_list_is_preserved(self):
        """Empty multimodal content lists should not be coerced to empty strings."""
        result = convert_messages([{"role": "user", "content": []}])
        self.assertEqual(result[0]["content"], [])

    def test_user_content_with_base64_image(self):
        """An image_url part is passed through unchanged; each provider converts
        it to its native image format at send time."""
        result = convert_messages(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What is this?"},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg=="
                            },
                        },
                    ],
                }
            ]
        )
        content = result[0]["content"]
        self.assertIsInstance(content, list)
        self.assertEqual(content[0], {"type": "text", "text": "What is this?"})
        self.assertEqual(
            content[1],
            {
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg=="},
            },
        )

    def test_user_content_with_base64_pdf(self):
        """A file part with a base64 PDF data URI becomes a standard file block,
        carrying mime_type and the original filename through to the provider."""
        result = convert_messages(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Summarize this."},
                        {
                            "type": "file",
                            "file": {
                                "filename": "contract.pdf",
                                "file_data": "data:application/pdf;base64,JVBERi0xLjQK",
                            },
                        },
                    ],
                }
            ]
        )
        content = result[0]["content"]
        self.assertIsInstance(content, list)
        self.assertEqual(
            content[1],
            {
                "type": "file",
                "base64": "JVBERi0xLjQK",
                "mime_type": "application/pdf",
                "filename": "contract.pdf",
            },
        )

    def test_user_content_image_remote_url(self):
        """A remote (non-data-URI) image URL part is passed through unchanged."""
        result = convert_messages(
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": "https://example.com/cat.png"},
                        },
                    ],
                }
            ]
        )
        self.assertEqual(
            result[0]["content"],
            [
                {
                    "type": "image_url",
                    "image_url": {"url": "https://example.com/cat.png"},
                }
            ],
        )

    def test_multimodal_blocks_convert_for_all_providers(self):
        """The standard blocks produced here must be accepted by OpenAI,
        Anthropic, and Google payload builders without needing network access."""
        msgs = convert_messages(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Read these."},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg=="
                            },
                        },
                        {
                            "type": "file",
                            "file": {
                                "filename": "doc.pdf",
                                "file_data": "data:application/pdf;base64,JVBERi0xLjQK",
                            },
                        },
                    ],
                }
            ]
        )

        # Anthropic: file block -> document with application/pdf media type.
        anthropic_opts = build_request_options(
            model="claude-sonnet-4-5", temperature=0.0, max_tokens=1024, messages=msgs
        )
        anthropic_payload = build_anthropic_payload(msgs, anthropic_opts, stream=False)
        anthropic_types = {
            b["type"] for b in anthropic_payload["messages"][0]["content"]
        }
        self.assertEqual(anthropic_types, {"text", "image", "document"})

        # OpenAI: file block -> file_data data URI.
        openai_opts = build_request_options(
            model="gpt-4.1", temperature=0.0, max_tokens=1024, messages=msgs
        )
        openai_payload = build_chat_payload(msgs, openai_opts, stream=False)
        openai_types = {b["type"] for b in openai_payload["messages"][0]["content"]}
        self.assertEqual(openai_types, {"text", "image_url", "file"})

        # Google: text + image inline bytes + PDF inline bytes.
        google_opts = build_request_options(
            model="gemini-2.5-flash", temperature=0.0, max_tokens=1024, messages=msgs
        )
        contents, _cfg = build_google_request(msgs, google_opts)
        self.assertEqual(len(contents), 1)
        self.assertEqual(len(contents[0].parts), 3)
        self.assertEqual(contents[0].parts[0].text, "Read these.")
        self.assertEqual(contents[0].parts[1].inline_data.mime_type, "image/png")
        self.assertEqual(contents[0].parts[2].inline_data.mime_type, "application/pdf")

    def test_full_tool_call_conversation(self):
        """End-to-end multi-turn with tool use: user → assistant (tool call) → tool result."""
        msgs = [
            {"role": "user", "content": "What's the weather in NYC?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_xyz",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "NYC"}',
                        },
                    }
                ],
            },
            {"role": "tool", "content": '{"temp": 68}', "tool_call_id": "call_xyz"},
        ]
        result = convert_messages(msgs)
        self.assertEqual(len(result), 3)
        self.assertEqual(result[0]["role"], "user")
        self.assertEqual(result[1]["role"], "assistant")
        self.assertEqual(len(result[1]["tool_calls"]), 1)
        self.assertEqual(result[2]["role"], "tool")
        self.assertEqual(result[2]["tool_call_id"], "call_xyz")


# ---------------------------------------------------------------------------
# llm_backend.validate_attachments
# ---------------------------------------------------------------------------


class TestValidateAttachments(unittest.TestCase):
    """Attachment gating must reject modalities a model can't handle, while never
    blocking a model whose capabilities are unknown."""

    CAPS = "tee_gateway.llm_backend.get_model_capabilities"

    @staticmethod
    def _image_msg(b64):
        return [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                    }
                ],
            }
        ]

    @staticmethod
    def _pdf_msg(b64):
        return [
            {
                "role": "user",
                "content": [
                    {
                        "type": "file",
                        "file": {
                            "filename": "a.pdf",
                            "file_data": f"data:application/pdf;base64,{b64}",
                        },
                    }
                ],
            }
        ]

    def test_plain_text_request_passes(self):
        validate_attachments([{"role": "user", "content": "hi"}], "gpt-5")

    def test_image_blocked_when_model_lacks_support(self):
        with mock.patch(self.CAPS, return_value={"image_inputs": False}):
            with self.assertRaises(AttachmentValidationError):
                validate_attachments(self._image_msg("aGVsbG8="), "grok-4")

    def test_retired_grok_models_block_images_from_registry(self):
        for model in ("grok-4", "grok-code-fast-1", "grok-3-mini"):
            with self.subTest(model=model):
                self.assertEqual(
                    get_model_capabilities(model).get("image_inputs"), False
                )
                with self.assertRaises(AttachmentValidationError):
                    validate_attachments(self._image_msg("aGVsbG8="), model)

    def test_image_allowed_when_model_supports(self):
        with mock.patch(self.CAPS, return_value={"image_inputs": True}):
            validate_attachments(self._image_msg("aGVsbG8="), "gpt-5")

    def test_fails_open_when_profile_unknown(self):
        with mock.patch(self.CAPS, return_value={}):
            validate_attachments(self._image_msg("aGVsbG8="), "seed-2.0-lite")

    def test_pdf_blocked_when_model_lacks_support(self):
        with mock.patch(
            self.CAPS, return_value={"image_inputs": True, "pdf_inputs": False}
        ):
            with self.assertRaises(AttachmentValidationError):
                validate_attachments(self._pdf_msg("JVBERi0="), "grok-4")


# ---------------------------------------------------------------------------
# llm_backend.canonical_user_content (request-hashing canonicalization)
# ---------------------------------------------------------------------------


class TestCanonicalUserContent(unittest.TestCase):
    """The signed request commits to text and attachment filenames, never the
    attachment bytes — those would bloat the signed payload for no benefit."""

    def test_string_content_passthrough(self):
        self.assertEqual(canonical_user_content("hello"), "hello")

    def test_attachment_keeps_filename_drops_bytes(self):
        content = [
            {"type": "text", "text": "summarize"},
            {
                "type": "file",
                "file": {
                    "filename": "a.pdf",
                    "file_data": "data:application/pdf;base64,JVBERi0xLjQK",
                },
            },
        ]
        out = canonical_user_content(content)
        self.assertEqual(out[0], {"type": "text", "text": "summarize"})
        self.assertEqual(out[1], {"type": "file", "filename": "a.pdf"})
        # The raw base64 must not appear anywhere in the signed payload.
        self.assertNotIn("JVBERi0xLjQK", json.dumps(out))

    def test_deterministic(self):
        content = [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBOR=="}}
        ]
        self.assertEqual(
            canonical_user_content(content), canonical_user_content(content)
        )


# ---------------------------------------------------------------------------
# Provider usage extraction (OpenAI-compat, Anthropic, Google)
# ---------------------------------------------------------------------------


class TestExtractUsage(unittest.TestCase):
    """Token usage and provider-reported USD cost feed dynamic x402 billing —
    wrong values mean under- or over-charging."""

    def test_openai_chat_completions_usage(self):
        usage = extract_openai_usage(
            {
                "prompt_tokens": 73141,
                "completion_tokens": 2141,
                "total_tokens": 75282,
                "prompt_tokens_details": {"audio_tokens": 0, "cached_tokens": 70000},
                "completion_tokens_details": {"reasoning_tokens": 100},
            },
            provider="openai",
        )
        self.assertEqual(
            usage,
            {
                "prompt_tokens": 73141,
                "completion_tokens": 2141,
                "total_tokens": 75282,
                "reasoning_tokens": 100,
                "cache_read_tokens": 70000,
                "cache_write_tokens": 0,
            },
        )

    def test_openai_responses_api_usage(self):
        usage = extract_openai_usage(
            {
                "input_tokens": 13,
                "output_tokens": 5,
                "total_tokens": 18,
                "input_tokens_details": {"cached_tokens": 4},
                "output_tokens_details": {"reasoning_tokens": 2},
            },
            provider="openai",
        )
        self.assertEqual(
            usage,
            {
                "prompt_tokens": 13,
                "completion_tokens": 5,
                "total_tokens": 18,
                "reasoning_tokens": 2,
                "cache_read_tokens": 4,
                "cache_write_tokens": 0,
            },
        )

    def test_openrouter_cache_counts_and_exact_usd_cost(self):
        usage = extract_openai_usage(
            {
                "prompt_tokens": 100,
                "completion_tokens": 7,
                "total_tokens": 107,
                "cost": 0.000425,
                "prompt_tokens_details": {
                    "cached_tokens": 60,
                    "cache_write_tokens": 30,
                },
            },
            provider="openrouter",
        )
        assert usage is not None
        self.assertEqual(usage["cache_read_tokens"], 60)
        self.assertEqual(usage["cache_write_tokens"], 30)
        self.assertEqual(usage["provider_cost_usd"], Decimal("0.000425"))

    def test_xai_ticks_and_reasoning_tokens_folded_into_completion(self):
        """xAI Chat Completions excludes reasoning_tokens from completion_tokens
        and reports exact USD cost in cost_in_usd_ticks (1e-10 USD per tick)."""
        usage = extract_openai_usage(
            {
                "prompt_tokens": 500,
                "completion_tokens": 40,
                "total_tokens": 640,
                "prompt_tokens_details": {"cached_tokens": 300},
                "completion_tokens_details": {"reasoning_tokens": 100},
                "cost_in_usd_ticks": 12_500_000,  # $0.00125
            },
            provider="x-ai",
        )
        assert usage is not None
        self.assertEqual(usage["prompt_tokens"], 500)
        self.assertEqual(usage["completion_tokens"], 140)
        self.assertEqual(usage["reasoning_tokens"], 100)
        self.assertEqual(usage["cache_read_tokens"], 300)
        self.assertEqual(usage["provider_cost_usd"], Decimal("0.00125"))

    def test_openai_handles_pydantic_details(self):
        class _Details:
            def model_dump(self):
                return {"cached_tokens": 40, "cache_write_tokens": 10}

        class _Usage:
            def model_dump(self):
                return {
                    "prompt_tokens": 100,
                    "completion_tokens": 5,
                    "total_tokens": 105,
                    "prompt_tokens_details": _Details(),
                }

        usage = extract_openai_usage(_Usage(), provider="openrouter")
        assert usage is not None
        self.assertEqual(usage["cache_read_tokens"], 40)
        self.assertEqual(usage["cache_write_tokens"], 10)

    def test_anthropic_cache_read_and_creation(self):
        """Anthropic excludes cache counts from input_tokens; extract_anthropic_usage
        adds them back so prompt_tokens is total input, without double-counting TTL splits."""
        for raw, write in (
            (
                {
                    "input_tokens": 100,
                    "output_tokens": 50,
                    "cache_read_input_tokens": 5000,
                    "cache_creation_input_tokens": 1200,
                },
                1200,
            ),
            (
                {
                    "input_tokens": 100,
                    "output_tokens": 50,
                    "cache_read_input_tokens": 5000,
                    "cache_creation_input_tokens": 0,
                    "cache_creation": {
                        "ephemeral_5m_input_tokens": 1200,
                        "ephemeral_1h_input_tokens": 0,
                    },
                },
                1200,
            ),
        ):
            with self.subTest(raw=raw):
                usage = extract_anthropic_usage(raw)
                assert usage is not None
                self.assertEqual(usage["prompt_tokens"], 6300)
                self.assertEqual(usage["completion_tokens"], 50)
                self.assertEqual(usage["cache_read_tokens"], 5000)
                self.assertEqual(usage["cache_write_tokens"], write)

    def test_anthropic_streaming_delta_merges_message_start_base(self):
        """During streaming, message_start has input/cache tokens and message_delta
        only carries cumulative output_tokens (leaving input fields None)."""
        base = {
            "input_tokens": 100,
            "cache_read_input_tokens": 500,
            "cache_creation_input_tokens": 200,
            "output_tokens": 1,
        }
        usage = extract_anthropic_usage(
            {"input_tokens": None, "output_tokens": 42}, base=base
        )
        assert usage is not None
        self.assertEqual(usage["prompt_tokens"], 800)
        self.assertEqual(usage["completion_tokens"], 42)
        self.assertEqual(usage["cache_read_tokens"], 500)
        self.assertEqual(usage["cache_write_tokens"], 200)

    def test_google_usage_with_thoughts_and_cache(self):
        usage = extract_google_usage(
            {
                "prompt_token_count": 200,
                "candidates_token_count": 30,
                "thoughts_token_count": 70,
                "cached_content_token_count": 120,
                "total_token_count": 300,
            }
        )
        self.assertEqual(
            usage,
            {
                "prompt_tokens": 200,
                "completion_tokens": 100,
                "total_tokens": 300,
                "reasoning_tokens": 70,
                "cache_read_tokens": 120,
                "cache_write_tokens": 0,
            },
        )

    def test_returns_none_when_usage_missing(self):
        self.assertIsNone(extract_openai_usage(None, provider="openai"))
        self.assertIsNone(extract_anthropic_usage(None))
        self.assertIsNone(extract_google_usage(None))


# ---------------------------------------------------------------------------
# Temperature omission, prompt caching, and wire-payload shaping
# ---------------------------------------------------------------------------


class TestTemperatureOmission(unittest.TestCase):
    """Models flagged ``supports_temperature=False`` must omit temperature from
    the outgoing wire payload across every provider."""

    _saved_config: Optional[ProviderConfig] = None

    @classmethod
    def setUpClass(cls) -> None:
        cls._saved_config = get_provider_config()
        set_provider_config(
            ProviderConfig(
                openai_api_key="test-openai-key",
                anthropic_api_key="test-anthropic-key",
                google_api_key="test-google-key",
                xai_api_key="test-xai-key",
                moonshot_api_key="test-moonshot-key",
                refuseless_api_key="test-refuseless-key",
                openrouter_api_key="test-openrouter-key",
            )
        )

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._saved_config is not None:
            set_provider_config(cls._saved_config)

    @staticmethod
    def _opts(
        model: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        messages=None,
        force_responses_api: bool = False,
        enable_prompt_cache: bool = True,
        reasoning_effort: Optional[str] = None,
    ):
        msgs = messages if messages is not None else [{"role": "user", "content": "hi"}]
        return build_request_options(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            messages=msgs,
            force_responses_api=force_responses_api,
            enable_prompt_cache=enable_prompt_cache,
            reasoning_effort=reasoning_effort,
        )

    def test_gpt_6_astra_omits_temperature(self):
        msgs = [{"role": "user", "content": "hi"}]
        opts = self._opts("gpt-6-astra", messages=msgs)
        self.assertIsNone(opts.temperature)
        payload = build_chat_payload(msgs, opts, stream=False)
        self.assertNotIn("temperature", payload)

    def test_gpt_6_astra_omits_temperature_on_responses_api(self):
        msgs = [{"role": "user", "content": "hi"}]
        opts = self._opts("gpt-6-astra", messages=msgs, force_responses_api=True)
        self.assertIsNone(opts.temperature)
        payload = build_responses_payload(msgs, opts, stream=False)
        self.assertNotIn("temperature", payload)

    def test_opus_omits_temperature(self):
        msgs = [{"role": "user", "content": "hi"}]
        opts = self._opts("claude-opus-5", messages=msgs)
        self.assertIsNone(opts.temperature)
        payload = build_anthropic_payload(msgs, opts, stream=False)
        self.assertNotIn("temperature", payload)

    def test_xai_requests_carry_a_conversation_cache_key_and_max_tokens(self):
        """xAI caches per server: every turn of a conversation sends the same
        prompt_cache_key, and xAI takes max_tokens rather than max_completion_tokens."""
        opening = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hello"},
        ]
        later_turn = opening + [
            {"role": "assistant", "content": "hi there"},
            {"role": "user", "content": "tell me more"},
        ]
        key1 = conversation_cache_key(opening)
        self.assertEqual(key1, conversation_cache_key(later_turn))
        self.assertNotEqual(
            key1,
            conversation_cache_key(
                [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "bye"},
                ]
            ),
        )

        opts = self._opts("grok-4.7", messages=opening, enable_prompt_cache=True)
        self.assertEqual(opts.prompt_cache_key, key1)
        payload = build_chat_payload(opening, opts, stream=False)
        self.assertEqual(payload["prompt_cache_key"], key1)
        self.assertEqual(payload["max_tokens"], 1024)
        self.assertNotIn("max_completion_tokens", payload)

        # OpenAI gets the same key and uses max_completion_tokens.
        oai_opts = self._opts("gpt-4.1", messages=opening, enable_prompt_cache=True)
        self.assertEqual(oai_opts.prompt_cache_key, key1)
        oai_payload = build_chat_payload(opening, oai_opts, stream=False)
        self.assertEqual(oai_payload["prompt_cache_key"], key1)
        self.assertEqual(oai_payload["max_completion_tokens"], 1024)
        self.assertNotIn("max_tokens", oai_payload)

        # The Responses API path (GPT-5.6+ with tools) carries it too.
        resp_payload = build_responses_payload(opening, oai_opts, stream=False)
        self.assertEqual(resp_payload["prompt_cache_key"], key1)

        # Single-shot completions opt out of caching: no key for anyone.
        for model in ("gpt-4.1", "grok-4.7"):
            no_cache = self._opts(model, messages=opening, enable_prompt_cache=False)
            self.assertIsNone(no_cache.prompt_cache_key)
            self.assertNotIn(
                "prompt_cache_key", build_chat_payload(opening, no_cache, stream=False)
            )

        # Providers outside PROMPT_CACHE_KEY_PROVIDERS never get one.
        other = self._opts("aion-3.5", messages=opening, enable_prompt_cache=True)
        self.assertIsNone(other.prompt_cache_key)

    def test_o3_maps_system_role_to_developer(self):
        msgs = [
            {"role": "system", "content": "Be terse."},
            {"role": "user", "content": "hi"},
        ]
        opts = self._opts("o3", messages=msgs)
        payload = build_chat_payload(msgs, opts, stream=False)
        self.assertEqual(payload["messages"][0]["role"], "developer")

    def test_anthropic_requests_automatic_prompt_caching(self):
        """Anthropic caches only on request: chat requests pass top-level
        cache_control (5-minute automatic caching), while /v1/completions
        sets enable_prompt_cache=False so single-shot prompts do not pay 1.25x."""
        msgs = [{"role": "user", "content": "hi"}]

        chat_opts = self._opts("claude-opus-5", messages=msgs, enable_prompt_cache=True)
        chat_payload = build_anthropic_payload(msgs, chat_opts, stream=False)
        self.assertEqual(chat_payload["cache_control"], {"type": "ephemeral"})

        comp_opts = self._opts(
            "claude-opus-5", messages=msgs, enable_prompt_cache=False
        )
        completion_payload = build_anthropic_payload(msgs, comp_opts, stream=False)
        self.assertNotIn("cache_control", completion_payload)

        # Caller-supplied block-level cache_control (e.g. 1h TTL billed at 2x
        # or >4 breakpoints) is stripped before reaching Anthropic.
        converted = convert_messages(
            [
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "text",
                            "text": "sys",
                            "cache_control": {"type": "ephemeral", "ttl": "1h"},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "hi",
                            "cache_control": {"type": "ephemeral", "ttl": "1h"},
                        }
                    ],
                },
            ]
        )
        stripped_opts = self._opts(
            "claude-opus-5", messages=converted, enable_prompt_cache=True
        )
        stripped_payload = build_anthropic_payload(
            converted, stripped_opts, stream=False
        )
        self.assertEqual(stripped_payload["cache_control"], {"type": "ephemeral"})
        for block in stripped_payload["system"]:
            self.assertNotIn("cache_control", block)
        for msg in stripped_payload["messages"]:
            for block in msg["content"]:
                self.assertNotIn("cache_control", block)

    def test_anthropic_stream_merges_cache_usage_across_message_start_and_delta(self):
        """Anthropic streaming reports input + cache counts on message_start
        and final output_tokens on message_delta (where input/cache fields are
        omitted/None). stream_anthropic must preserve the initial cache counts."""
        from types import SimpleNamespace

        events = [
            SimpleNamespace(
                type="message_start",
                message=SimpleNamespace(
                    usage={
                        "input_tokens": 100,
                        "cache_read_input_tokens": 2000,
                        "cache_creation_input_tokens": 500,
                        "output_tokens": 1,
                    }
                ),
            ),
            SimpleNamespace(
                type="content_block_delta",
                delta=SimpleNamespace(type="text_delta", text="OK"),
            ),
            SimpleNamespace(
                type="message_delta",
                usage={"output_tokens": 15},
                delta=SimpleNamespace(stop_reason="end_turn"),
            ),
        ]
        fake_client = mock.MagicMock()
        fake_client.messages.create.return_value = iter(events)

        msgs = [{"role": "user", "content": "hi"}]
        opts = self._opts("claude-sonnet-5-5", messages=msgs, enable_prompt_cache=True)
        with mock.patch(
            "tee_gateway.providers.anthropic_provider._make_client",
            return_value=fake_client,
        ):
            chunks = list(
                stream_anthropic(
                    msgs, opts, api_key="sk-ant-test", http_client=mock.MagicMock()
                )
            )

        usage_chunks = [c.usage for c in chunks if c.usage is not None]
        self.assertEqual(len(usage_chunks), 2)
        self.assertEqual(
            usage_chunks[-1],
            {
                "prompt_tokens": 2600,
                "completion_tokens": 15,
                "total_tokens": 2615,
                "reasoning_tokens": 0,
                "cache_read_tokens": 2000,
                "cache_write_tokens": 500,
            },
        )

    def test_anthropic_stream_preserves_nested_cache_creation_across_delta(self):
        """If message_start reports cache writes only under nested
        cache_creation.ephemeral_5m_input_tokens, message_delta must still
        preserve cache_write_tokens in the final usage snapshot."""
        from types import SimpleNamespace

        events = [
            SimpleNamespace(
                type="message_start",
                message=SimpleNamespace(
                    usage={
                        "input_tokens": 100,
                        "cache_read_input_tokens": 0,
                        "cache_creation_input_tokens": 0,
                        "cache_creation": {
                            "ephemeral_5m_input_tokens": 1800,
                            "ephemeral_1h_input_tokens": 0,
                        },
                        "output_tokens": 1,
                    }
                ),
            ),
            SimpleNamespace(
                type="message_delta",
                usage={"output_tokens": 12},
                delta=SimpleNamespace(stop_reason="end_turn"),
            ),
        ]
        fake_client = mock.MagicMock()
        fake_client.messages.create.return_value = iter(events)

        msgs = [{"role": "user", "content": "hi"}]
        opts = self._opts("claude-sonnet-5-5", messages=msgs, enable_prompt_cache=True)
        with mock.patch(
            "tee_gateway.providers.anthropic_provider._make_client",
            return_value=fake_client,
        ):
            chunks = list(
                stream_anthropic(
                    msgs, opts, api_key="sk-ant-test", http_client=mock.MagicMock()
                )
            )

        usage_chunks = [c.usage for c in chunks if c.usage is not None]
        self.assertEqual(
            usage_chunks[-1],
            {
                "prompt_tokens": 1900,
                "completion_tokens": 12,
                "total_tokens": 1912,
                "reasoning_tokens": 0,
                "cache_read_tokens": 0,
                "cache_write_tokens": 1800,
            },
        )

    def test_gemini_4_argon_omits_temperature(self):
        msgs = [{"role": "user", "content": "hi"}]
        opts = self._opts("gemini-4-argon", messages=msgs)
        self.assertIsNone(opts.temperature)
        _, config = build_google_request(msgs, opts)
        self.assertIsNone(config.temperature)

    def test_gemini_nano_banana_3_omits_max_output_tokens(self):
        """Nano Banana 3 answers 400 INVALID_ARGUMENT ("max_output_tokens is
        not supported for this model") when the cap is sent, so it is left out;
        every other Gemini model still gets it."""
        msgs = [{"role": "user", "content": "draw a cat"}]
        _, config = build_google_request(
            msgs, self._opts("gemini-nano-banana-3", messages=msgs, max_tokens=1024)
        )
        self.assertIsNone(config.max_output_tokens)

        _, config = build_google_request(
            msgs, self._opts("gemini-nano-banana-2.1", messages=msgs, max_tokens=1024)
        )
        self.assertEqual(config.max_output_tokens, 1024)

    def test_gemini_3_plus_tool_replay_injects_skip_thought_signature_and_groups_tools(
        self,
    ):
        """Gemini 3+ requires a thought_signature on the first functionCall of
        each replayed model turn (and groups parallel tool responses into one
        user Content turn). Gemini 2.5 does not receive the sentinel."""
        msgs = [
            {"role": "user", "content": "check two cities"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": "get_temp",
                            "arguments": '{"city": "Tokyo"}',
                        },
                    },
                    {
                        "id": "c2",
                        "type": "function",
                        "function": {
                            "name": "get_temp",
                            "arguments": '{"city": "Paris"}',
                        },
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": '{"temp": 42}'},
            {"role": "tool", "tool_call_id": "c2", "content": '{"temp": 18}'},
        ]

        # Gemini 3.5: first functionCall gets sentinel, sibling stays None,
        # and the two tool messages merge into one user Content turn.
        g3_opts = self._opts("gemini-3.5-flash-lite", messages=msgs)
        g3_contents, _ = build_google_request(msgs, g3_opts)
        self.assertEqual(len(g3_contents), 3)
        model_parts = g3_contents[1].parts
        assert model_parts is not None
        self.assertEqual(
            model_parts[0].thought_signature, b"skip_thought_signature_validator"
        )
        self.assertIsNone(model_parts[1].thought_signature)
        tool_parts = g3_contents[2].parts
        assert tool_parts is not None
        self.assertEqual(len(tool_parts), 2)
        self.assertEqual(tool_parts[0].function_response.name, "get_temp")
        self.assertEqual(tool_parts[1].function_response.name, "get_temp")

        # Gemini 2.5: no skip_thought_signature_validator sentinel injected.
        g25_opts = self._opts("gemini-2.5-flash", messages=msgs)
        g25_contents, _ = build_google_request(msgs, g25_opts)
        g25_model_parts = g25_contents[1].parts
        assert g25_model_parts is not None
        self.assertIsNone(g25_model_parts[0].thought_signature)

        # Caller-supplied real thought_signature is preserved verbatim.
        real_sig = b"opaque-gemini-sig-bytes"
        signed_msgs = [
            msgs[0],
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "extra_content": {
                            "google": {
                                "thought_signature": base64.b64encode(real_sig).decode(
                                    "ascii"
                                )
                            }
                        },
                        "function": {
                            "name": "get_temp",
                            "arguments": '{"city": "Tokyo"}',
                        },
                    }
                ],
            },
            msgs[2],
        ]
        signed_contents, _ = build_google_request(signed_msgs, g3_opts)
        signed_parts = signed_contents[1].parts
        assert signed_parts is not None
        self.assertEqual(signed_parts[0].thought_signature, real_sig)

    def test_gemini_image_model_omits_temperature(self):
        msgs = [{"role": "user", "content": "draw a cat"}]
        opts = self._opts("gemini-nano-banana-3", messages=msgs)
        self.assertIsNone(opts.temperature)
        _, config = build_google_request(msgs, opts)
        self.assertIsNone(config.temperature)
        self.assertEqual(config.response_modalities, ["TEXT", "IMAGE"])

    def test_gemini_image_model_keeps_temperature(self):
        msgs = [{"role": "user", "content": "draw a cat"}]
        opts = self._opts("gemini-nano-banana-2.1", messages=msgs)
        self.assertEqual(opts.temperature, 0.0)
        _, config = build_google_request(msgs, opts)
        self.assertEqual(config.temperature, 0.0)

    def test_temperature_supporting_model_keeps_it(self):
        msgs = [{"role": "user", "content": "hi"}]
        opts = self._opts("gpt-4.1", messages=msgs)
        self.assertEqual(opts.temperature, 0.0)
        payload = build_chat_payload(msgs, opts, stream=False)
        self.assertEqual(payload.get("temperature"), 0.0)

    def test_refuseless_glm_effort_maps_to_a_listed_level(self):
        # GLM-5.4 takes only low, high and max; any other level is a 400.
        msgs = [{"role": "user", "content": "hi"}]
        for sent, expected in (
            ("none", "low"),
            ("low", "low"),
            ("medium", "high"),
            ("high", "high"),
        ):
            with self.subTest(effort=sent):
                opts = self._opts(
                    "glm-5.4-abliterated", messages=msgs, reasoning_effort=sent
                )
                payload = build_chat_payload(msgs, opts, stream=False)
                self.assertEqual(payload["reasoning_effort"], expected)
                self.assertNotIn("temperature", payload)

    def test_forced_temperature_still_applied(self):
        msgs = [{"role": "user", "content": "hi"}]
        opts = self._opts("o4-mini", messages=msgs)
        self.assertEqual(opts.temperature, 1.0)
        payload = build_chat_payload(msgs, opts, stream=False)
        self.assertEqual(payload.get("temperature"), 1.0)

    def test_every_supports_temperature_false_model_builds_without_it(self):
        """Registry-wide: nothing flagged False may reach a provider with a value."""
        msgs = [{"role": "user", "content": "hi"}]
        for supported in SupportedModel:
            cfg = supported.value
            if cfg.supports_temperature or cfg.image_generation:
                continue
            with self.subTest(model=cfg.api_name):
                opts = self._opts(cfg.api_name, messages=msgs)
                self.assertIsNone(opts.temperature)
                if cfg.provider == "anthropic":
                    self.assertNotIn(
                        "temperature", build_anthropic_payload(msgs, opts, stream=False)
                    )
                elif cfg.provider == "google":
                    _, gcfg = build_google_request(msgs, opts)
                    self.assertIsNone(gcfg.temperature)
                else:
                    self.assertNotIn(
                        "temperature", build_chat_payload(msgs, opts, stream=False)
                    )


class TestOpenRouterProviderRouting(unittest.TestCase):
    """OpenRouter models route by price unless the registry pins a provider,
    and always request exact USD usage accounting (usage.include=True)."""

    @staticmethod
    def _payload(model: str, reasoning_effort: Optional[str] = None) -> dict:
        msgs = [{"role": "user", "content": "hi"}]
        opts = build_request_options(
            model=model,
            temperature=0.0,
            max_tokens=1024,
            messages=msgs,
            reasoning_effort=reasoning_effort,
        )
        return build_chat_payload(msgs, opts, stream=False)

    def test_ergo_1_0_pinned_to_bedrock_global(self):
        payload = self._payload("ergo-1.0")
        self.assertEqual(payload["model"], "amazon/ergo-1.0")
        self.assertNotIn("temperature", payload)
        self.assertEqual(
            payload["extra_body"],
            {
                "provider": {
                    "order": ["amazon-bedrock/global"],
                    "allow_fallbacks": False,
                },
                "usage": {"include": True},
            },
        )

    def test_deepseek_v4_pro_pinned_to_relace(self):
        payload = self._payload("deepseek-v4-pro")
        self.assertEqual(payload["model"], "deepseek/deepseek-v4-pro-0813")
        self.assertEqual(
            payload["extra_body"],
            {
                "provider": {"order": ["relace"], "allow_fallbacks": False},
                "usage": {"include": True},
            },
        )

    def test_unpinned_model_sorts_by_price(self):
        payload = self._payload("hy4-flash")
        self.assertEqual(
            payload["extra_body"],
            {"provider": {"sort": "price"}, "usage": {"include": True}},
        )


class TestReasoningEffortTranslation(unittest.TestCase):
    """One translation per provider; omitted means nothing is sent."""

    @staticmethod
    def _payload(
        model: str,
        *,
        temperature: float = 0.0,
        reasoning_effort: Optional[str] = None,
    ) -> dict:
        msgs = [{"role": "user", "content": "hi"}]
        opts = build_request_options(
            model=model,
            temperature=temperature,
            max_tokens=1024,
            messages=msgs,
            reasoning_effort=reasoning_effort,
        )
        return build_chat_payload(msgs, opts, stream=False)

    def test_omitted_sends_nothing(self):
        payload = self._payload("deepseek-v4-flash")
        self.assertNotIn("reasoning_effort", payload)
        self.assertNotIn("extra_body", payload)

    def test_modelark_none_is_the_thinking_switch_alone(self):
        payload = self._payload("deepseek-v4-flash", reasoning_effort="none")
        self.assertEqual(payload["extra_body"], {"thinking": {"type": "disabled"}})
        self.assertNotIn("reasoning_effort", payload)

    def test_modelark_level_is_sent_as_is(self):
        payload = self._payload("deepseek-v4-flash", reasoning_effort="high")
        self.assertEqual(payload["reasoning_effort"], "high")
        self.assertNotIn("extra_body", payload)

    def test_openrouter_uses_its_reasoning_object(self):
        payload = self._payload("deepseek-v4-pro", reasoning_effort="none")
        self.assertEqual(payload["extra_body"]["reasoning"], {"effort": "none"})
        self.assertEqual(
            payload["extra_body"]["provider"],
            {"order": ["relace"], "allow_fallbacks": False},
        )
        self.assertEqual(payload["extra_body"]["usage"], {"include": True})

    def test_openrouter_kimi_never_sends_none(self):
        # K3.2 Flash always thinks; OpenRouter rejects effort "none" for it.
        for sent, expected in (("none", "low"), ("low", "low"), ("medium", "medium")):
            with self.subTest(sent=sent):
                payload = self._payload("kimi-k3.2-flash", reasoning_effort=sent)
                self.assertEqual(
                    payload["extra_body"]["reasoning"], {"effort": expected}
                )
                self.assertNotIn("temperature", payload)

    def test_refuseless_kimi_maps_to_its_three_levels(self):
        for sent, expected in (
            ("none", "low"),
            ("low", "low"),
            ("medium", "high"),
            ("high", "high"),
        ):
            with self.subTest(sent=sent):
                payload = self._payload("kimi-k3.1-pro", reasoning_effort=sent)
                self.assertEqual(payload["reasoning_effort"], expected)

    def test_refuseless_deepseek_fast_keeps_none(self):
        for sent, expected in (
            ("none", "none"),
            ("low", "low"),
            ("medium", "high"),
            ("high", "high"),
        ):
            with self.subTest(sent=sent):
                payload = self._payload(
                    "deepseek-v4.1-flash-abliterated-fast",
                    temperature=0.7,
                    reasoning_effort=sent,
                )
                self.assertEqual(payload["reasoning_effort"], expected)
                self.assertEqual(payload["temperature"], 0.7)

    def test_refuseless_kimi_omitted_sends_nothing(self):
        payload = self._payload("kimi-k3.1-pro")
        self.assertEqual(payload["model"], "kimi-k3.1-pro-abliterated")
        self.assertNotIn("reasoning_effort", payload)
        self.assertNotIn("temperature", payload)

    def test_nearai_sends_medium_up_to_high(self):
        for sent, expected in (
            ("none", "none"),
            ("low", "low"),
            ("medium", "high"),
            ("high", "high"),
        ):
            with self.subTest(sent=sent):
                payload = self._payload(
                    "deepseek-v4.1-flash-abliterated", reasoning_effort=sent
                )
                self.assertEqual(payload["reasoning_effort"], expected)

    def test_nearai_omitted_sends_nothing(self):
        payload = self._payload("deepseek-v4.1-flash-abliterated")
        self.assertEqual(
            payload["model"], "deepseek-ai/DeepSeek-V4.1-Flash-1017-abliterated"
        )
        self.assertEqual(payload["temperature"], 0.0)
        self.assertNotIn("reasoning_effort", payload)

    def test_refuseless_deepseek_omitted_sends_nothing(self):
        payload = self._payload("deepseek-v4.1-flash-abliterated-refuseless")
        self.assertEqual(payload["model"], "deepseek-v4.1-flash-abliterated")
        self.assertEqual(payload["temperature"], 0.0)
        self.assertNotIn("reasoning_effort", payload)

    def test_openai_takes_it_as_is(self):
        payload = self._payload("gpt-5.4", reasoning_effort="low")
        self.assertEqual(payload["reasoning_effort"], "low")


if __name__ == "__main__":
    unittest.main()
