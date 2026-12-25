"""Fast HF loader contracts for SGLang and downstream Transformers CI.

Run with the Transformers checkout under test installed:
    python -m pytest test/registered/unit/utils/test_hf_transformers_loading.py

Use real auto-loaders with local config/tokenizer/processor files. No model
weights, Hub downloads, server, GPU, or mocked Transformers APIs are needed.
"""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import (
    AutoConfig,
    CLIPImageProcessor,
    Gemma4Config,
    Gemma4UnifiedAudioConfig,
    Gemma4UnifiedConfig,
    Gemma4UnifiedTextConfig,
    Gemma4UnifiedVisionConfig,
    LlavaProcessor,
    PreTrainedTokenizerFast,
)

from sglang.srt.hf_transformers import (
    get_config,
    get_context_length,
    get_hf_text_config,
    get_processor,
    get_rope_config,
    get_tokenizer,
)
from sglang.srt.utils.patch_tokenizer import unpatch_tokenizer
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestHFTransformersLoading(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.model_path = directory.name

    def write_config(self, config):
        Path(self.model_path, "config.json").write_text(json.dumps(config))

    def text_config(self):
        return {
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "vocab_size": 16,
            "max_position_embeddings": 512,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 0,
        }

    def write_multimodal_config(self):
        self.write_config(
            {
                "model_type": "llava",
                "architectures": ["LlavaForConditionalGeneration"],
                "image_token_index": 3,
                "text_config": self.text_config(),
                "vision_config": {
                    "model_type": "clip_vision_model",
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "image_size": 28,
                    "patch_size": 14,
                },
            }
        )

    def make_tokenizer(self):
        vocab = ["<pad>", "<bos>", "<eos>", "<image>", "<unk>", "hello", "world"]
        backend = Tokenizer(
            WordLevel({token: i for i, token in enumerate(vocab)}, unk_token="<unk>")
        )
        backend.pre_tokenizer = WhitespaceSplit()
        return PreTrainedTokenizerFast(
            tokenizer_object=backend,
            pad_token="<pad>",
            bos_token="<bos>",
            eos_token="<eos>",
            unk_token="<unk>",
            additional_special_tokens=["<image>"],
            chat_template="{% for message in messages %}{{ message['content'] }}{{ eos_token }}{% endfor %}",
        )

    def test_text_config_loads_with_context_length_and_rope(self):
        self.write_config(self.text_config())

        config = get_config(
            self.model_path, trust_remote_code=False, local_files_only=True
        )
        text = get_hf_text_config(config)

        self.assertIs(text, config)
        self.assertEqual(config.architectures, ["LlamaForCausalLM"])
        self.assertEqual(text.num_key_value_heads, 2)
        self.assertEqual(get_context_length(text), 512)
        theta, rope = get_rope_config(text)
        self.assertEqual(theta, 10000.0)
        self.assertEqual(rope["rope_type"], "default")

    def test_nested_config_override_preserves_text_config(self):
        self.write_multimodal_config()

        config = get_config(
            self.model_path,
            trust_remote_code=False,
            local_files_only=True,
            model_override_args={"text_config": {"max_position_embeddings": 1024}},
        )
        text = get_hf_text_config(config)

        self.assertIs(text, config.text_config)
        self.assertEqual(config.architectures, ["LlavaForConditionalGeneration"])
        self.assertEqual(text.model_type, "llama")
        self.assertEqual(text.hidden_size, 32)
        self.assertEqual(text.eos_token_id, 2)
        self.assertEqual(get_context_length(text), 1024)
        self.assertEqual(config.vision_config.patch_size, 14)

    def llama3_rope_config(self):
        config = self.text_config()
        config["rope_parameters"] = {
            "rope_type": "llama3",
            "rope_theta": 500000.0,
            "factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 128,
        }
        return config

    def test_rope_scaling_override_merges_with_checkpoint(self):
        # Regression for #41227: v5's rope_scaling setter replaces
        # rope_parameters wholesale, dropping an unmentioned rope_theta.
        self.write_config(self.llama3_rope_config())
        restated = {
            "rope_type": "llama3",
            "factor": 32.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 128,
        }

        for key in ("rope_scaling", "rope_parameters"):
            with self.subTest(key=key):
                config = get_config(
                    self.model_path,
                    trust_remote_code=False,
                    local_files_only=True,
                    model_override_args={key: restated},
                )
                theta, rope = get_rope_config(get_hf_text_config(config))

                self.assertEqual(theta, 500000.0)
                self.assertEqual(rope["factor"], 32.0)
                self.assertEqual(rope["rope_type"], "llama3")

        config = get_config(
            self.model_path,
            trust_remote_code=False,
            local_files_only=True,
            model_override_args={"rope_scaling": {"rope_theta": 1000000.0}},
        )
        theta, rope = get_rope_config(get_hf_text_config(config))

        self.assertEqual(theta, 1000000.0)
        self.assertEqual(rope["factor"], 8.0)

    def test_tokenizer_loading_preserves_batch_special_tokens_and_chat(self):
        self.write_config(self.text_config())
        self.make_tokenizer().save_pretrained(self.model_path)

        tokenizer = get_tokenizer(self.model_path, local_files_only=True)
        self.addCleanup(unpatch_tokenizer, tokenizer)

        self.assertEqual(
            tokenizer.encode("hello world", add_special_tokens=False), [5, 6]
        )
        batch = tokenizer(
            ["hello world", "hello"], padding=True, add_special_tokens=False
        )
        self.assertEqual(batch["input_ids"], [[5, 6], [5, 0]])
        self.assertEqual(batch["attention_mask"], [[1, 1], [1, 0]])
        self.assertEqual(tokenizer.decode([5, 6]), "hello world")
        self.assertEqual(tokenizer.encode("<image>", add_special_tokens=False), [3])
        self.assertEqual(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": "hello"}],
                tokenize=True,
                return_dict=False,
            ),
            [5, 2],
        )

    def test_processor_loading_preserves_image_tokens_and_backend(self):
        self.write_multimodal_config()
        processor = LlavaProcessor(
            image_processor=CLIPImageProcessor(
                size={"shortest_edge": 28},
                crop_size={"height": 28, "width": 28},
            ),
            tokenizer=self.make_tokenizer(),
            patch_size=14,
            num_additional_image_tokens=1,
            vision_feature_select_strategy="default",
        )
        processor.save_pretrained(self.model_path)
        image = Image.new("RGB", (28, 28), color=(255, 0, 0))

        for backend in ("pil", "torchvision"):
            with self.subTest(backend=backend):
                loaded = get_processor(
                    self.model_path,
                    local_files_only=True,
                    image_processor_backend=backend,
                )
                self.addCleanup(unpatch_tokenizer, loaded.tokenizer)
                self.assertEqual(loaded.image_processor.backend, backend)
                batch = loaded(text="<image> hello", images=image, return_tensors="pt")

                self.assertEqual(batch["pixel_values"].shape, (1, 3, 28, 28))
                self.assertEqual(batch["pixel_values"].device.type, "cpu")
                self.assertTrue(torch.isfinite(batch["pixel_values"]).all())
                self.assertEqual(batch["input_ids"].tolist(), [[3, 3, 3, 3, 5]])
                self.assertEqual(batch["attention_mask"].tolist(), [[1, 1, 1, 1, 1]])

    def write_remote_processor_checkpoint(self):
        """Write a checkpoint whose processor only the manual fallback can build.

        Its preprocessor_config.json names a built-in processor_class plus an
        auto_map.AutoProcessor module, and neither declares a feature extractor
        this model type maps to. The module creates a marker file on import.
        """
        self.write_multimodal_config()
        self.make_tokenizer().save_pretrained(self.model_path)
        Path(self.model_path, "preprocessor_config.json").write_text(
            json.dumps(
                {
                    "processor_class": "Wav2Vec2Processor",
                    "auto_map": {"AutoProcessor": "processing_custom.CustomProcessor"},
                }
            )
        )
        marker = Path(self.model_path, "imported")
        Path(self.model_path, "processing_custom.py").write_text(
            f"open({str(marker)!r}, 'w').close()\n\n"
            "from transformers import ProcessorMixin\n\n\n"
            "class CustomProcessor(ProcessorMixin):\n"
            "    def __init__(self, feature_extractor=None, tokenizer=None):\n"
            "        self.feature_extractor = feature_extractor\n"
            "        self.tokenizer = tokenizer\n"
        )
        return marker

    def test_processor_fallback_does_not_import_untrusted_checkpoint_code(self):
        # The built-in processor_class sends AutoProcessor down its local branch
        # past its trust check. Its feature extractor then fails to resolve, and
        # the manual fallback imported auto_map.AutoProcessor without checking.
        marker = self.write_remote_processor_checkpoint()

        with self.assertRaisesRegex(ValueError, "trust_remote_code"):
            get_processor(
                self.model_path, trust_remote_code=False, local_files_only=True
            )
        self.assertFalse(marker.exists())

    def test_processor_fallback_builds_trusted_checkpoint_processor(self):
        marker = self.write_remote_processor_checkpoint()

        processor = get_processor(
            self.model_path, trust_remote_code=True, local_files_only=True
        )
        self.addCleanup(unpatch_tokenizer, processor.tokenizer)

        self.assertTrue(marker.exists())
        self.assertEqual(type(processor).__name__, "CustomProcessor")
        self.assertEqual(
            processor.tokenizer.encode("hello world", add_special_tokens=False),
            [5, 6],
        )


class TestGemma4UnifiedConfigLoading(unittest.TestCase):
    """QAT exports omit computed fields supplied by the native unified configs."""

    def load_config(self, **overrides):
        config_dict = {
            "model_type": "gemma4_unified",
            "architectures": ["Gemma4UnifiedForConditionalGeneration"],
            "text_config": {
                "model_type": "gemma4_unified_text",
                "hidden_size": 3840,
                "num_hidden_layers": 6,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "num_global_key_value_heads": 1,
                "attention_k_eq_v": True,
                "head_dim": 256,
                "global_head_dim": 512,
                "layer_types": ["sliding_attention"] * 5 + ["full_attention"],
            },
            "vision_config": {
                "model_type": "gemma4_unified_vision",
                "patch_size": 16,
                "pooling_kernel_size": 3,
                "mm_embed_dim": 3840,
                "mm_posemb_size": 1120,
                "output_proj_dims": 3840,
            },
            "audio_config": {
                "model_type": "gemma4_unified_audio",
                "audio_embed_dim": 640,
            },
        }
        config_dict.update(overrides)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        Path(directory.name, "config.json").write_text(json.dumps(config_dict))
        return (
            AutoConfig.from_pretrained(directory.name, local_files_only=True),
            get_config(directory.name, trust_remote_code=False, local_files_only=True),
        )

    def test_qat_config_restores_derived_modality_fields(self):
        for config in self.load_config():
            with self.subTest(loader=type(config).__name__):
                self.assertIs(type(config), Gemma4UnifiedConfig)
                self.assertIsInstance(config.text_config, Gemma4UnifiedTextConfig)
                self.assertIsInstance(config.vision_config, Gemma4UnifiedVisionConfig)
                self.assertIsInstance(config.audio_config, Gemma4UnifiedAudioConfig)
                self.assertEqual(config.vision_config.model_patch_size, 48)
                self.assertEqual(config.audio_config.hidden_size, 640)
                self.assertEqual(config.audio_config.output_proj_dims, 640)
                self.assertEqual(config.audio_config.audio_samples_per_token, 640)

    def test_non_qat_explicit_derived_fields_remain_compatible(self):
        for config in self.load_config(
            vision_config={
                "model_type": "gemma4_unified_vision",
                "patch_size": 16,
                "pooling_kernel_size": 3,
                "model_patch_size": 48,
                "output_proj_dims": 3840,
            },
            audio_config={
                "model_type": "gemma4_unified_audio",
                "audio_embed_dim": 640,
                "hidden_size": 640,
                "output_proj_dims": 640,
                "audio_samples_per_token": 640,
            },
        ):
            self.assertIs(type(config), Gemma4UnifiedConfig)
            self.assertEqual(config.vision_config.model_patch_size, 48)
            self.assertEqual(config.audio_config.output_proj_dims, 640)

    def test_derived_fields_follow_non_default_dimensions(self):
        for config in self.load_config(
            vision_config={"patch_size": 8, "pooling_kernel_size": 2},
            audio_config={"audio_embed_dim": 320},
        ):
            self.assertEqual(config.vision_config.model_patch_size, 16)
            self.assertEqual(config.audio_config.output_proj_dims, 320)
            self.assertEqual(config.audio_config.audio_samples_per_token, 320)

    def test_optional_modalities_stay_disabled(self):
        for config in self.load_config(vision_config=None, audio_config=None):
            self.assertIsNone(config.vision_config)
            self.assertIsNone(config.audio_config)

    def test_attention_shape_normalization_is_preserved(self):
        _, config = self.load_config()
        text = config.text_config
        self.assertFalse(config.is_heterogeneous)
        self.assertFalse(text.is_heterogeneous)
        self.assertEqual((text.head_dim, text.num_key_value_heads), (512, 1))
        self.assertEqual((text.swa_head_dim, text.swa_num_key_value_heads), (256, 8))
        self.assertEqual(config.eoa_token_id, config.eoa_token_index)

    def test_tower_based_gemma4_keeps_its_native_config(self):
        for config in self.load_config(
            model_type="gemma4",
            architectures=["Gemma4ForConditionalGeneration"],
            text_config={"model_type": "gemma4_text"},
            vision_config=None,
            audio_config=None,
        ):
            self.assertIs(type(config), Gemma4Config)


if __name__ == "__main__":
    unittest.main()
