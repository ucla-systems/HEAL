#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Use official lm_eval RULER tasks with the paper's two instances per length."""

import argparse
from functools import cache, wraps
import json
from pathlib import Path


def two_samples(generator):
    @wraps(generator)
    def limited(*args, **kwargs):
        # VT creates one short in-context example before its evaluation samples.
        if kwargs.get("num_samples", 500) != 1:
            kwargs["num_samples"] = 2
        return generator(*args, **kwargs)
    return limited


def pinned_tokenizer(model_args):
    """RULER 0.4.9.2 otherwise ignores tokenizer_revision when creating tasks."""
    from lm_eval.tasks.ruler import common_utils

    @cache
    def load(identifier, revision):
        return common_utils.AutoTokenizer.from_pretrained(
            identifier, revision=revision, trust_remote_code=True)

    def get_tokenizer(tokenizer=None, pretrained=None, **kwargs):
        identifier = tokenizer or pretrained or model_args.get("tokenizer") or model_args["pretrained"]
        revision = (kwargs.get("tokenizer_revision") or kwargs.get("revision")
                    or model_args.get("tokenizer_revision") or model_args.get("revision"))
        return load(identifier, revision)

    common_utils.get_tokenizer = get_tokenizer
    return get_tokenizer


def main() -> None:
    from lm_eval import utils
    from lm_eval.__main__ import cli_evaluate

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--model_args", required=True)
    args, _ = parser.parse_known_args()
    get_tokenizer = pinned_tokenizer(json.loads(args.model_args))

    # lm_eval's YAML loader imports task helpers by file each time. Adapt the
    # actual function globals returned by that loader, not a separate module copy.
    original_import = utils.import_function
    generators = {"niah_utils": "generate_samples", "vt_utils": "sys_vartrack_w_noise_random",
                  "fwe_utils": "sys_kwext", "qa_utils": "generate_samples"}

    def task_function(loader, node, yaml_path):
        function = original_import(loader, node, yaml_path)
        if Path(yaml_path).parent.name == "ruler":
            if "get_tokenizer" in function.__globals__:
                function.__globals__["get_tokenizer"] = get_tokenizer
            module = loader.construct_scalar(node).split(".")[0]
            name = generators.get(module)
            if name and name in function.__globals__:
                function.__globals__[name] = two_samples(function.__globals__[name])
        return function

    utils.import_function = task_function
    cli_evaluate()


if __name__ == "__main__":
    main()
