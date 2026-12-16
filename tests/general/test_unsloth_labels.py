# Copyright (c) ModelScope Contributors. All rights reserved.
from types import SimpleNamespace

from swift.trainers.mixin import SwiftMixin


def test_unsloth_keeps_full_labels_by_default():
    model = SimpleNamespace(model_meta=SimpleNamespace(is_multimodal=False), forward=lambda logits_to_keep=0: None)
    template = SimpleNamespace(get_base_model=lambda m: m)
    for backend, request, expected in [('unsloth', None, False), ('unsloth', True, True), ('peft', None, True),
                                       ('peft', False, False)]:
        args = SimpleNamespace(tuner_backend=backend, use_logits_to_keep=request)
        trainer = SimpleNamespace(model=model, template=template, args=args)
        assert SwiftMixin.get_use_logits_to_keep(trainer) is expected
        assert args.use_logits_to_keep is expected
