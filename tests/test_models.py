import pytest
import torch
from transformers import AutoModelForSequenceClassification, BertConfig, DistilBertConfig

from sentiment.models import METHODS, apply_method, count_parameters, load

HEAD = {
    "distilbert": {
        "pre_classifier.weight": 32 * 32,
        "pre_classifier.bias": 32,
        "classifier.weight": 3 * 32,
        "classifier.bias": 3,
    },
    "modernbert": {
        "head.dense.weight": 32 * 32,
        "head.norm.weight": 32,
        "classifier.weight": 3 * 32,
        "classifier.bias": 3,
    },
}
# Per layer. DistilBERT: 4 targets of 32x32. ModernBERT: 32 -> 96 and 32 -> 32. Rank is 16.
LORA = {"distilbert": 4 * 16 * (32 + 32), "modernbert": 16 * (32 + 96) + 16 * (32 + 32)}
# Per layer. One factor per output of the attention targets and per input of the feed-forward one.
IA3 = {"distilbert": 32 + 32 + 64, "modernbert": 96 + 64}
LORA_MODULES = {
    "distilbert": {"q_lin", "k_lin", "v_lin", "out_lin"},
    "modernbert": {"Wqkv", "Wo"},
}
IA3_MODULES = {"distilbert": {"k_lin", "v_lin", "lin2"}, "modernbert": {"Wqkv", "Wo"}}
KINDS = ["distilbert", "modernbert"]


def build(tiny, kind, method):
    model, _ = load(tiny[kind])
    return apply_method(model, method, tiny[kind])


def trainable(model):
    return {name: p.numel() for name, p in model.named_parameters() if p.requires_grad}


def split_head(names):
    """Separate the trainable copy of the head that PEFT makes from the adapter weights."""
    head = {n: size for n, size in names.items() if ".modules_to_save." in n}
    adapter = {n: size for n, size in names.items() if n not in head}
    clean = {
        n.removeprefix("base_model.")
        .removeprefix("model.")
        .replace("modules_to_save.default.", ""): s
        for n, s in head.items()
    }
    return clean, adapter


@pytest.mark.parametrize("kind", KINDS)
def test_baseline_trains_nothing(tiny, kind):
    assert trainable(build(tiny, kind, "baseline")) == {}


@pytest.mark.parametrize("kind", KINDS)
def test_classifier_trains_only_the_head(tiny, kind):
    assert trainable(build(tiny, kind, "classifier")) == HEAD[kind]


@pytest.mark.parametrize("kind", KINDS)
def test_full_trains_everything(tiny, kind):
    trained, total = count_parameters(build(tiny, kind, "full"))
    assert trained == total > 0


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    ("method", "modules", "per_layer"), [("lora", LORA_MODULES, LORA), ("ia3", IA3_MODULES, IA3)]
)
def test_adapters_attach_to_every_layer(tiny, kind, method, modules, per_layer):
    head, adapter = split_head(trainable(build(tiny, kind, method)))
    assert head == HEAD[kind]
    assert all(f".{method}_" in name for name in adapter)
    # Two layers in the tiny model.
    assert sum(adapter.values()) == 2 * per_layer[kind]
    for layer in ("0", "1"):
        attached = {n.split(f".{method}_")[0].split(".")[-1] for n in adapter if f".{layer}." in n}
        assert attached == modules[kind]


@pytest.mark.parametrize("kind", KINDS)
def test_prompt_tuning_trains_virtual_tokens_and_head(tiny, kind):
    head, adapter = split_head(trainable(build(tiny, kind, "prompt")))
    assert adapter == {"prompt_encoder.default.embedding.weight": 15 * 32}
    assert head == HEAD[kind]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("method", [m for m in METHODS if m != "baseline"])
def test_one_step_changes_only_trainable_weights(tiny, kind, method):
    torch.manual_seed(0)
    model = build(tiny, kind, method)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    names = set(trainable(model))
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1.0)
    ids = torch.randint(5, 50, (4, 8))
    mask = torch.ones_like(ids)
    model(input_ids=ids, attention_mask=mask, labels=torch.tensor([0, 1, 2, 0])).loss.backward()
    optimizer.step()
    changed = {n for n, p in model.named_parameters() if not torch.equal(p, before[n])}
    assert changed
    assert changed <= names


@pytest.mark.parametrize(
    ("method", "expected"),
    [("classifier", 592_899), ("lora", 1_182_723), ("ia3", 620_547), ("full", 66_955_779)],
)
def test_trainable_counts_on_distilbert_base_size(method, expected):
    """The default DistilBertConfig has the size of distilbert-base-uncased."""
    with torch.device("meta"):
        model = AutoModelForSequenceClassification.from_config(DistilBertConfig(num_labels=3))
        model = apply_method(model, method, "unused")
    assert count_parameters(model)[0] == expected


def test_unsupported_architecture_is_an_error():
    config = BertConfig(
        vocab_size=20,
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=1,
        intermediate_size=8,
    )
    model = AutoModelForSequenceClassification.from_config(config)
    with pytest.raises(ValueError, match="bert"):
        apply_method(model, "lora", "unused")
