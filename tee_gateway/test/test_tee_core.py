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
from typing import Optional
from unittest import mock

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding
from eth_hash.auto import keccak
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from tee_gateway import ohttp
from tee_gateway.config import ProviderConfig
from tee_gateway.llm_backend import (
    AttachmentValidationError,
    canonical_user_content,
    convert_messages,
    extract_usage,
    get_chat_model_cached,
    get_provider_config,
    set_provider_config,
    validate_attachments,
)
from tee_gateway.model_registry import SupportedModel, get_model_config, get_rate_card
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
    """convert_messages translates OpenAI-format message dicts into LangChain
    message objects that are sent to each provider. Incorrect conversion would
    silently corrupt every request."""

    def test_user_message(self):
        result = convert_messages([{"role": "user", "content": "Hello"}])
        self.assertIsInstance(result[0], HumanMessage)
        self.assertEqual(result[0].content, "Hello")

    def test_system_message(self):
        result = convert_messages([{"role": "system", "content": "Be concise"}])
        self.assertIsInstance(result[0], SystemMessage)
        self.assertEqual(result[0].content, "Be concise")

    def test_assistant_message(self):
        result = convert_messages([{"role": "assistant", "content": "Sure!"}])
        self.assertIsInstance(result[0], AIMessage)
        self.assertEqual(result[0].content, "Sure!")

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
        self.assertIsInstance(result[0], ToolMessage)
        self.assertEqual(result[0].tool_call_id, "call_abc123")
        self.assertEqual(result[0].content, '{"temperature": 72}')

    def test_assistant_message_with_tool_calls(self):
        """Tool call arguments must be JSON-parsed from the string form."""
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
        self.assertIsInstance(result[0], AIMessage)
        self.assertEqual(len(result[0].tool_calls), 1)
        tc = result[0].tool_calls[0]
        self.assertEqual(tc["name"], "get_weather")
        self.assertEqual(tc["args"], {"location": "San Francisco"})
        self.assertEqual(tc["id"], "call_1")

    def test_multi_turn_order_preserved(self):
        msgs = [
            {"role": "system", "content": "System prompt"},
            {"role": "user", "content": "User question"},
            {"role": "assistant", "content": "Assistant reply"},
        ]
        result = convert_messages(msgs)
        self.assertEqual(len(result), 3)
        self.assertIsInstance(result[0], SystemMessage)
        self.assertIsInstance(result[1], HumanMessage)
        self.assertIsInstance(result[2], AIMessage)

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
        self.assertIsInstance(result[0], HumanMessage)
        self.assertEqual(
            result[0].content,
            [
                {"type": "text", "text": "Hello "},
                {"type": "text", "text": "world"},
            ],
        )

    def test_empty_user_content_list_is_preserved(self):
        """Empty multimodal content lists should not be coerced to empty strings."""
        result = convert_messages([{"role": "user", "content": []}])
        self.assertIsInstance(result[0], HumanMessage)
        self.assertEqual(result[0].content, [])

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
        content = result[0].content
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
        content = result[0].content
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
            result[0].content,
            [
                {
                    "type": "image_url",
                    "image_url": {"url": "https://example.com/cat.png"},
                }
            ],
        )

    def test_multimodal_blocks_convert_for_providers(self):
        """The standard blocks produced here must be accepted by the provider
        message converters — otherwise multimodal requests fail at send time.
        This guards the cross-provider contract without needing network access."""
        from langchain_anthropic.chat_models import _format_messages
        from langchain_openai.chat_models.base import _convert_message_to_dict

        msg = convert_messages(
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
        )[0]

        # Anthropic: file block -> document with application/pdf media type.
        _system, anthropic_msgs = _format_messages([msg])
        anthropic_types = {b["type"] for b in anthropic_msgs[0]["content"]}
        self.assertEqual(anthropic_types, {"text", "image", "document"})

        # OpenAI: file block -> file_data data URI.
        openai_msg = _convert_message_to_dict(msg)
        openai_types = {b["type"] for b in openai_msg["content"]}
        self.assertEqual(openai_types, {"text", "image_url", "file"})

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
        self.assertIsInstance(result[0], HumanMessage)
        self.assertIsInstance(result[1], AIMessage)
        self.assertEqual(len(result[1].tool_calls), 1)
        self.assertIsInstance(result[2], ToolMessage)
        self.assertEqual(result[2].tool_call_id, "call_xyz")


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
        # No model instantiation should be needed for a text-only request.
        validate_attachments([{"role": "user", "content": "hi"}], "gpt-5")

    def test_image_blocked_when_model_lacks_support(self):
        with mock.patch(self.CAPS, return_value={"image_inputs": False}):
            with self.assertRaises(AttachmentValidationError):
                validate_attachments(self._image_msg("aGVsbG8="), "grok-4")

    def test_image_allowed_when_model_supports(self):
        with mock.patch(self.CAPS, return_value={"image_inputs": True}):
            validate_attachments(self._image_msg("aGVsbG8="), "gpt-5")

    def test_fails_open_when_profile_unknown(self):
        # Empty profile (no capability data) must not block — provider decides.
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
# llm_backend.extract_usage
# ---------------------------------------------------------------------------


class TestExtractUsage(unittest.TestCase):
    """Token usage feeds the dynamic x402 payment amount — wrong values mean
    under- or over-charging."""

    def test_extracts_all_token_counts(self):
        mock_resp = type(
            "R",
            (),
            {
                "usage_metadata": {
                    "input_tokens": 10,
                    "output_tokens": 20,
                    "total_tokens": 30,
                }
            },
        )()
        usage = extract_usage(mock_resp)
        self.assertEqual(usage["prompt_tokens"], 10)
        self.assertEqual(usage["completion_tokens"], 20)
        self.assertEqual(usage["total_tokens"], 30)

    def test_returns_none_when_usage_metadata_is_none(self):
        mock_resp = type("R", (), {"usage_metadata": None})()
        self.assertIsNone(extract_usage(mock_resp))

    def test_no_cache_details_reports_zero_cached(self):
        mock_resp = type(
            "R",
            (),
            {"usage_metadata": {"input_tokens": 10, "output_tokens": 2}},
        )()
        usage = extract_usage(mock_resp)
        self.assertEqual(usage["cache_read_tokens"], 0)
        self.assertEqual(usage["cache_write_tokens"], 0)

    def test_openai_compatible_cache_read(self):
        """langchain-openai (OpenAI, OpenRouter, xAI, ModelArk) maps
        prompt_tokens_details.cached_tokens to input_token_details.cache_read;
        prompt_tokens still counts the cached tokens."""
        mock_resp = type(
            "R",
            (),
            {
                "usage_metadata": {
                    "input_tokens": 73141,
                    "output_tokens": 2141,
                    "total_tokens": 75282,
                    "input_token_details": {"audio": None, "cache_read": 70000},
                }
            },
        )()
        usage = extract_usage(mock_resp)
        self.assertEqual(usage["prompt_tokens"], 73141)
        self.assertEqual(usage["cache_read_tokens"], 70000)
        self.assertEqual(usage["cache_write_tokens"], 0)

    def test_anthropic_cache_read_and_creation(self):
        """langchain-anthropic reports writes as cache_creation, or split by
        TTL with cache_creation zeroed; the split must not double count."""
        for details, write in (
            ({"cache_read": 5000, "cache_creation": 1200}, 1200),
            (
                {
                    "cache_read": 5000,
                    "cache_creation": 0,
                    "ephemeral_5m_input_tokens": 1200,
                    "ephemeral_1h_input_tokens": 0,
                },
                1200,
            ),
        ):
            with self.subTest(details=details):
                mock_resp = type(
                    "R",
                    (),
                    {
                        "usage_metadata": {
                            "input_tokens": 6300,
                            "output_tokens": 50,
                            "total_tokens": 6350,
                            "input_token_details": details,
                        }
                    },
                )()
                usage = extract_usage(mock_resp)
                self.assertEqual(usage["cache_read_tokens"], 5000)
                self.assertEqual(usage["cache_write_tokens"], write)

    def test_raw_openrouter_cache_counts(self):
        mock_resp = type(
            "R",
            (),
            {
                "usage_metadata": None,
                "response_metadata": {
                    "token_usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": 7,
                        "total_tokens": 107,
                        "prompt_tokens_details": {
                            "cached_tokens": 60,
                            "cache_write_tokens": 30,
                        },
                    }
                },
            },
        )()
        usage = extract_usage(mock_resp)
        self.assertEqual(usage["cache_read_tokens"], 60)
        self.assertEqual(usage["cache_write_tokens"], 30)

    def test_recovers_openrouter_cache_write_when_usage_metadata_drops_it(self):
        """langchain-openai populates usage_metadata with cache_read only,
        dropping OpenRouter/OpenAI's cache_write_tokens; extract_usage
        recovers cache_write_tokens from raw response_metadata.token_usage."""
        mock_resp = type(
            "R",
            (),
            {
                "usage_metadata": {
                    "input_tokens": 100,
                    "output_tokens": 7,
                    "total_tokens": 107,
                    "input_token_details": {"cache_read": 60},
                },
                "response_metadata": {
                    "token_usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": 7,
                        "total_tokens": 107,
                        "prompt_tokens_details": {
                            "cached_tokens": 60,
                            "cache_write_tokens": 30,
                        },
                    }
                },
            },
        )()
        usage = extract_usage(mock_resp)
        self.assertEqual(usage["cache_read_tokens"], 60)
        self.assertEqual(usage["cache_write_tokens"], 30)

    def test_extract_usage_handles_pydantic_prompt_tokens_details(self):
        class _Details:
            def model_dump(self):
                return {"cached_tokens": 40, "cache_write_tokens": 10}

        mock_resp = type(
            "R",
            (),
            {
                "usage_metadata": None,
                "response_metadata": {
                    "token_usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": 5,
                        "total_tokens": 105,
                        "prompt_tokens_details": _Details(),
                    }
                },
            },
        )()
        usage = extract_usage(mock_resp)
        self.assertEqual(usage["cache_read_tokens"], 40)
        self.assertEqual(usage["cache_write_tokens"], 10)

    def test_returns_none_when_attribute_missing(self):
        mock_resp = type("R", (), {})()
        self.assertIsNone(extract_usage(mock_resp))

    def test_falls_back_to_raw_chat_completion_usage(self):
        mock_resp = type(
            "R",
            (),
            {
                "usage_metadata": None,
                "response_metadata": {
                    "token_usage": {
                        "prompt_tokens": 11,
                        "completion_tokens": 7,
                        "total_tokens": 18,
                        "completion_tokens_details": {"reasoning_tokens": 3},
                    }
                },
            },
        )()
        usage = extract_usage(mock_resp)
        self.assertEqual(
            usage,
            {
                "prompt_tokens": 11,
                "completion_tokens": 7,
                "total_tokens": 18,
                "reasoning_tokens": 3,
                "cache_read_tokens": 0,
                "cache_write_tokens": 0,
            },
        )

    def test_falls_back_to_raw_responses_usage(self):
        mock_resp = type(
            "R",
            (),
            {
                "usage_metadata": None,
                "response_metadata": {
                    "usage": {
                        "input_tokens": 13,
                        "output_tokens": 5,
                        "total_tokens": 18,
                        "output_tokens_details": {"reasoning_tokens": 2},
                    }
                },
            },
        )()
        usage = extract_usage(mock_resp)
        self.assertEqual(
            usage,
            {
                "prompt_tokens": 13,
                "completion_tokens": 5,
                "total_tokens": 18,
                "reasoning_tokens": 2,
                "cache_read_tokens": 0,
                "cache_write_tokens": 0,
            },
        )


if __name__ == "__main__":
    unittest.main()


# ---------------------------------------------------------------------------
# temperature omission (supports_temperature=False)
# ---------------------------------------------------------------------------


class TestTemperatureOmission(unittest.TestCase):
    """Models flagged ``supports_temperature=False`` must be constructed with no
    temperature at all.

    Clients always send a temperature (chat-app pins 0.0, and it is part of the
    signed request hash), so a model whose API rejects the field — Anthropic
    from Opus 4.7 on, OpenAI from GPT-6 Astra on — fails every single request
    with HTTP 400 "Unsupported parameter: 'temperature' is not supported with
    this model" unless the backend drops it. ``None`` is what makes each
    langchain-<provider> package omit the key from the outgoing payload.
    """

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
        get_chat_model_cached.cache_clear()

    def test_gpt_6_astra_omits_temperature(self):
        model = get_chat_model_cached("gpt-6-astra", 0.0, 1024)
        self.assertIsNone(model.temperature)
        self.assertNotIn("temperature", model._default_params)

    def test_gpt_6_astra_omits_temperature_on_responses_api(self):
        """The Responses API path (used when tools are bound) must drop it too."""
        model = get_chat_model_cached("gpt-6-astra", 0.0, 1024, True)
        self.assertIsNone(model.temperature)
        self.assertNotIn("temperature", model._default_params)

    def test_opus_omits_temperature(self):
        model = get_chat_model_cached("claude-opus-5", 0.0, 1024)
        self.assertIsNone(model.temperature)

    def test_xai_requests_carry_a_conversation_cache_key(self):
        """xAI caches per server: every turn of a conversation sends the same
        prompt_cache_key so it reaches the server holding its cache."""
        from tee_gateway.llm_backend import prompt_cache_kwargs

        opening = [SystemMessage(content="sys"), HumanMessage(content="hello")]
        later_turn = opening + [
            AIMessage(content="hi there"),
            HumanMessage(content="tell me more"),
        ]
        first = prompt_cache_kwargs("x-ai", opening)
        self.assertEqual(first, prompt_cache_kwargs("x-ai", later_turn))
        self.assertNotEqual(
            first,
            prompt_cache_kwargs(
                "x-ai", [SystemMessage(content="sys"), HumanMessage(content="bye")]
            ),
        )
        self.assertEqual(prompt_cache_kwargs("openai", opening), {})

        model = get_chat_model_cached("grok-4.7", 0.0, 1024)
        payload = model._get_request_payload(opening, **first)
        self.assertEqual(payload["prompt_cache_key"], first["prompt_cache_key"])

    def test_anthropic_requests_automatic_prompt_caching(self):
        """Anthropic caches only on request: chat requests pass top-level
        cache_control via prompt_cache_kwargs (5-minute automatic caching),
        while calls without prompt_cache_kwargs (/v1/completions) omit it so
        single-shot prompts do not pay the 1.25x cache-write premium."""
        from tee_gateway.llm_backend import convert_messages, prompt_cache_kwargs

        model = get_chat_model_cached("claude-opus-5", 0.0, 1024)
        msgs = [HumanMessage(content="hi")]

        kwargs = prompt_cache_kwargs("anthropic", msgs)
        self.assertEqual(kwargs, {"cache_control": {"type": "ephemeral"}})
        chat_payload = model._get_request_payload(msgs, **kwargs)
        self.assertEqual(chat_payload["cache_control"], {"type": "ephemeral"})

        completion_payload = model._get_request_payload(msgs)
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
        stripped_payload = model._get_request_payload(converted, **kwargs)
        self.assertEqual(stripped_payload["cache_control"], {"type": "ephemeral"})
        for block in stripped_payload["system"]:
            self.assertNotIn("cache_control", block)
        for msg in stripped_payload["messages"]:
            for block in msg["content"]:
                self.assertNotIn("cache_control", block)

    def test_gemini_4_argon_omits_temperature(self):
        """langchain-google-genai rejects temperature=None at construction, so
        the Google path has to clear it afterwards — and it must then be absent
        from the generation config actually sent."""
        model = get_chat_model_cached("gemini-4-argon", 0.0, 1024)
        self.assertIsNone(model.temperature)
        self.assertIsNone(model._prepare_params(stop=None).temperature)

    def test_gemini_image_model_omits_temperature(self):
        """The inline-image Google path builds its own client and must clear
        temperature the same way."""
        model = get_chat_model_cached("gemini-nano-banana-3", 0.0, 1024)
        self.assertIsNone(model.temperature)
        self.assertIsNone(model._prepare_params(stop=None).temperature)

    def test_gemini_image_model_keeps_temperature(self):
        model = get_chat_model_cached("gemini-nano-banana-2.1", 0.0, 1024)
        self.assertEqual(model.temperature, 0.0)

    def test_temperature_supporting_model_keeps_it(self):
        model = get_chat_model_cached("gpt-4.1", 0.0, 1024)
        self.assertEqual(model.temperature, 0.0)
        self.assertEqual(model._default_params.get("temperature"), 0.0)

    def test_forced_temperature_still_applied(self):
        model = get_chat_model_cached("o4-mini", 0.0, 1024)
        self.assertEqual(model.temperature, 1.0)

    def test_every_supports_temperature_false_model_builds_without_it(self):
        """Registry-wide: nothing flagged False may reach a provider with a value."""
        for supported in SupportedModel:
            cfg = supported.value
            if cfg.supports_temperature or cfg.image_generation:
                continue
            with self.subTest(model=cfg.api_name):
                model = get_chat_model_cached(cfg.api_name, 0.0, 1024)
                self.assertIsNone(model.temperature)


class TestOpenRouterProviderRouting(unittest.TestCase):
    """OpenRouter models route by price unless the registry pins a provider."""

    _saved_config: Optional[ProviderConfig] = None

    @classmethod
    def setUpClass(cls) -> None:
        cls._saved_config = get_provider_config()
        set_provider_config(ProviderConfig(openrouter_api_key="test-openrouter-key"))

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._saved_config is not None:
            set_provider_config(cls._saved_config)
        get_chat_model_cached.cache_clear()

    def test_ergo_1_0_pinned_to_bedrock_global(self):
        # The bare "amazon-bedrock" slug would also match its pricier us
        # endpoint, which the registry rate would under-bill.
        model = get_chat_model_cached("ergo-1.0", 0.0, 1024)
        self.assertEqual(model.model_name, "amazon/ergo-1.0")
        self.assertIsNone(model.temperature)
        self.assertEqual(
            model.extra_body,
            {
                "provider": {
                    "order": ["amazon-bedrock/global"],
                    "allow_fallbacks": False,
                }
            },
        )

    def test_deepseek_v4_pro_pinned_to_together(self):
        model = get_chat_model_cached("deepseek-v4-pro", 0.0, 1024)
        self.assertEqual(model.model_name, "deepseek/deepseek-v4-pro-0813")
        self.assertEqual(
            model.extra_body,
            {"provider": {"order": ["together"], "allow_fallbacks": False}},
        )

    def test_unpinned_model_sorts_by_price(self):
        model = get_chat_model_cached("hy3", 0.0, 1024)
        self.assertEqual(model.extra_body, {"provider": {"sort": "price"}})


class TestReasoningEffortTranslation(unittest.TestCase):
    """One translation per provider; omitted means nothing is sent."""

    _saved_config: Optional[ProviderConfig] = None

    @classmethod
    def setUpClass(cls) -> None:
        cls._saved_config = get_provider_config()
        set_provider_config(
            ProviderConfig(
                openai_api_key="test-openai-key",
                bytedance_api_key="test-bytedance-key",
                openrouter_api_key="test-openrouter-key",
                moonshot_api_key="test-moonshot-key",
                nearai_api_key="test-nearai-key",
                refuseless_api_key="test-refuseless-key",
            )
        )

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._saved_config is not None:
            set_provider_config(cls._saved_config)
        get_chat_model_cached.cache_clear()

    def test_omitted_sends_nothing(self):
        model = get_chat_model_cached("deepseek-v4-flash", 0.0, 1024)
        self.assertIsNone(model.reasoning_effort)
        self.assertIsNone(model.extra_body)

    def test_modelark_none_is_the_thinking_switch_alone(self):
        model = get_chat_model_cached("deepseek-v4-flash", 0.0, 1024, False, "none")
        self.assertEqual(model.extra_body, {"thinking": {"type": "disabled"}})
        self.assertNotIn("reasoning_effort", model._default_params)

    def test_modelark_level_is_sent_as_is(self):
        model = get_chat_model_cached("deepseek-v4-flash", 0.0, 1024, False, "high")
        self.assertEqual(model._default_params["reasoning_effort"], "high")
        self.assertIsNone(model.extra_body)

    def test_openrouter_uses_its_reasoning_object(self):
        model = get_chat_model_cached("deepseek-v4-pro", 0.0, 1024, False, "none")
        self.assertEqual(model.extra_body["reasoning"], {"effort": "none"})
        self.assertEqual(
            model.extra_body["provider"],
            {"order": ["together"], "allow_fallbacks": False},
        )

    def test_refuseless_kimi_maps_to_its_three_levels(self):
        # Kimi K3 takes low/high/max only and cannot turn thinking off; the
        # abliterated weights on Refuseless keep those levels.
        for sent, expected in (
            ("none", "low"),
            ("low", "low"),
            ("medium", "high"),
            ("high", "high"),
        ):
            with self.subTest(sent=sent):
                model = get_chat_model_cached("kimi-k3.1-pro", 0.0, 1024, False, sent)
                self.assertEqual(model._default_params["reasoning_effort"], expected)

    def test_refuseless_deepseek_fast_keeps_none(self):
        for sent, expected in (
            ("none", "none"),
            ("low", "low"),
            ("medium", "high"),
            ("high", "high"),
        ):
            with self.subTest(sent=sent):
                model = get_chat_model_cached(
                    "deepseek-v4.1-flash-abliterated-fast", 0.7, 1024, False, sent
                )
                self.assertEqual(model._default_params["reasoning_effort"], expected)
                self.assertEqual(
                    str(model.openai_api_base), "https://api.refuseless.com/v1"
                )
                self.assertEqual(model.temperature, 0.7)

    def test_refuseless_kimi_omitted_sends_nothing(self):
        model = get_chat_model_cached("kimi-k3.1-pro", 0.0, 1024)
        self.assertEqual(model.model_name, "kimi-k3.1-pro-abliterated")
        self.assertEqual(str(model.openai_api_base), "https://api.refuseless.com/v1")
        self.assertIsNone(model.temperature)
        self.assertNotIn("reasoning_effort", model._default_params)
        self.assertNotIn("temperature", model._default_params)

    def test_nearai_sends_medium_up_to_high(self):
        for sent, expected in (
            ("none", "none"),
            ("low", "low"),
            ("medium", "high"),
            ("high", "high"),
        ):
            with self.subTest(sent=sent):
                model = get_chat_model_cached(
                    "deepseek-v4.1-flash-abliterated", 0.0, 1024, False, sent
                )
                self.assertEqual(model._default_params["reasoning_effort"], expected)

    def test_nearai_omitted_sends_nothing(self):
        model = get_chat_model_cached("deepseek-v4.1-flash-abliterated", 0.0, 1024)
        self.assertEqual(
            model.model_name, "deepseek-ai/DeepSeek-V4.1-Flash-1017-abliterated"
        )
        self.assertEqual(str(model.openai_api_base), "https://cloud-api.near.ai/v1")
        # It takes a temperature, so the pinned 0.0 is sent.
        self.assertEqual(model.temperature, 0.0)
        self.assertNotIn("reasoning_effort", model._default_params)

    def test_refuseless_deepseek_omitted_sends_nothing(self):
        model = get_chat_model_cached(
            "deepseek-v4.1-flash-abliterated-refuseless", 0.0, 1024
        )
        self.assertEqual(model.model_name, "deepseek-v4.1-flash-abliterated")
        self.assertEqual(str(model.openai_api_base), "https://api.refuseless.com/v1")
        self.assertEqual(model.temperature, 0.0)
        self.assertNotIn("reasoning_effort", model._default_params)

    def test_openai_takes_it_as_is(self):
        model = get_chat_model_cached("gpt-5.4", 0.0, 1024, False, "low")
        self.assertEqual(model._default_params["reasoning_effort"], "low")
