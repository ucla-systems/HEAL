#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run fixed LightEval with the paper's eager/Triton vLLM settings."""


def main():
    from lighteval.models.vllm import vllm_model

    original_llm = vllm_model.LLM

    def paper_llm(*args, **kwargs):
        kwargs.update(enforce_eager=True, attention_backend="TRITON_ATTN")
        return original_llm(*args, **kwargs)

    vllm_model.LLM = paper_llm
    from lighteval.__main__ import app
    app()


if __name__ == "__main__":
    main()
