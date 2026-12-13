"""Evaluation metrics for Proact-VL2: F1, LiveU, FinalQ, and MM-TrajQ.

The judge-based metrics call any OpenAI-compatible endpoint (see
``gpt_client_utils``). ``adapt_predictions`` converts the
``streaming_eval.shard*.json`` outputs of ``proactvl.eval.run_eval_shard`` into
the schema the metrics read.
"""
