"""Load a model and set which parameters each fine-tuning method trains."""

from dataclasses import dataclass
from pathlib import Path

from peft import (
    IA3Config,
    LoraConfig,
    PromptTuningConfig,
    PromptTuningInit,
    TaskType,
    get_peft_model,
)
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors, trainers
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DistilBertConfig,
    ModernBertConfig,
    PreTrainedTokenizerFast,
)

from sentiment.data import LABELS

PROMPT_INIT_TEXT = "Predict if sentiment of this review is positive, negative, or neutral."
PROMPT_PREFIX = "Sentiment classification of this message:"
VIRTUAL_TOKENS = 15


@dataclass(frozen=True)
class Architecture:
    """Module names of one model family."""

    head: tuple[str, ...]
    lora_targets: tuple[str, ...]
    ia3_targets: tuple[str, ...]
    ia3_feedforward: tuple[str, ...]


ARCHITECTURES = {
    "distilbert": Architecture(
        head=("pre_classifier", "classifier"),
        lora_targets=("q_lin", "k_lin", "v_lin", "out_lin"),
        ia3_targets=("k_lin", "v_lin", "ffn.lin2"),
        ia3_feedforward=("ffn.lin2",),
    ),
    # ModernBERT has one fused projection for query, key and value.
    "modernbert": Architecture(
        head=("head", "classifier"),
        lora_targets=("attn.Wqkv", "attn.Wo"),
        ia3_targets=("attn.Wqkv", "mlp.Wo"),
        ia3_feedforward=("mlp.Wo",),
    ),
}


@dataclass(frozen=True)
class Method:
    """Default training settings of one method."""

    epochs: int
    batch_size: int
    learning_rate: float
    warmup_steps: int = 0
    weight_decay: float = 0.0
    text_prefix: str = ""


# baseline, classifier and prompt repeat the recorded runs; the others were never recorded.
METHODS = {
    "baseline": Method(epochs=0, batch_size=64, learning_rate=0.0),
    "classifier": Method(epochs=10, batch_size=8, learning_rate=5e-5),
    "lora": Method(epochs=5, batch_size=32, learning_rate=2e-4),
    "ia3": Method(epochs=10, batch_size=32, learning_rate=1e-3),
    "prompt": Method(8, 16, 0.0006672367170464204, 393, 6.290644294586145e-06, PROMPT_PREFIX),
    "full": Method(epochs=5, batch_size=16, learning_rate=5e-5, weight_decay=0.01),
}


def architecture_of(model) -> Architecture:
    model_type = model.config.model_type
    if model_type not in ARCHITECTURES:
        raise ValueError(f"Model type {model_type!r} is not supported: {sorted(ARCHITECTURES)}")
    return ARCHITECTURES[model_type]


def load(name: str):
    """Load a classifier with three outputs and its tokenizer."""
    model = AutoModelForSequenceClassification.from_pretrained(
        name,
        num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id={label: i for i, label in enumerate(LABELS)},
    )
    return model, AutoTokenizer.from_pretrained(name)


def apply_method(model, method: str, tokenizer_name: str):
    """Freeze everything, then make trainable only what the method trains."""
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}: {sorted(METHODS)}")
    arch = architecture_of(model)
    if method == "full":
        return model
    for parameter in model.parameters():
        parameter.requires_grad = False
    if method == "baseline":
        return model
    if method == "classifier":
        for name, parameter in model.named_parameters():
            parameter.requires_grad = name.split(".")[0] in arch.head
        return model
    return get_peft_model(model, peft_config(method, model, tokenizer_name))


def peft_config(method: str, model, tokenizer_name: str):
    """Build the PEFT config. In all three the classification head is trained too."""
    arch = architecture_of(model)
    if method == "lora":
        return LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=16,
            lora_alpha=32,
            lora_dropout=0.1,
            target_modules=list(arch.lora_targets),
            modules_to_save=list(arch.head),
        )
    if method == "ia3":
        return IA3Config(
            task_type=TaskType.SEQ_CLS,
            target_modules=list(arch.ia3_targets),
            feedforward_modules=list(arch.ia3_feedforward),
            modules_to_save=list(arch.head),
        )
    return PromptTuningConfig(
        task_type=TaskType.SEQ_CLS,
        num_virtual_tokens=VIRTUAL_TOKENS,
        token_dim=model.config.hidden_size,
        num_layers=model.config.num_hidden_layers,
        num_attention_heads=model.config.num_attention_heads,
        prompt_tuning_init=PromptTuningInit.TEXT,
        prompt_tuning_init_text=PROMPT_INIT_TEXT,
        tokenizer_name_or_path=tokenizer_name,
        modules_to_save=list(arch.head),
    )


def count_parameters(model) -> tuple[int, int]:
    """Return (trainable, total)."""
    sizes = [(p.numel(), p.requires_grad) for p in model.parameters()]
    return sum(n for n, trainable in sizes if trainable), sum(n for n, _ in sizes)


def build_tiny(out_dir: Path, texts: list[str], model_type: str = "distilbert") -> str:
    """Save a tiny model with random weights and a small tokenizer; return its folder."""
    special = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    core = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    core.normalizer = normalizers.BertNormalizer(lowercase=True)
    core.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    trainer = trainers.WordPieceTrainer(vocab_size=1000, special_tokens=special)
    core.train_from_iterator([*texts, PROMPT_INIT_TEXT, PROMPT_PREFIX], trainer)
    core.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)]
    )
    names = zip(["pad_token", "unk_token", "cls_token", "sep_token", "mask_token"], special)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=core, model_input_names=["input_ids", "attention_mask"], **dict(names)
    )

    vocab_size, labels = len(tokenizer), len(LABELS)
    if model_type == "distilbert":
        config = DistilBertConfig(
            vocab_size=vocab_size, dim=32, hidden_dim=64, n_layers=2, n_heads=2, num_labels=labels
        )
    else:
        config = ModernBertConfig(
            vocab_size=vocab_size,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_labels=labels,
            pad_token_id=0,
            cls_token_id=2,
            bos_token_id=2,
            sep_token_id=3,
            eos_token_id=3,
        )
    AutoModelForSequenceClassification.from_config(config).save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    return str(out_dir)
