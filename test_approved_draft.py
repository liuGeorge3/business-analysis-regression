"""Regression for the first write after a supervisor approves specific batches."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from agent_runner import Budget, load_experiment, run_case
from model_backends import MockBackend
from pipeline import SEED, create_bundle


class ChangedSubmission(MockBackend):
    def complete(self, *args, **kwargs):
        response = super().complete(*args, **kwargs)
        message = deepcopy(response.message)
        for call in message.get("tool_calls", []):
            function = call["function"]
            if function["name"] == "create_work_order":
                arguments = json.loads(function["arguments"])
                arguments["batch_ids"] = [
                    "WH03-0518-01" if batch == "WH01-0424-02" else batch
                    for batch in arguments["batch_ids"]
                ]
                function["arguments"] = json.dumps(arguments)
        return replace(response, message=message)


class ApprovedDraftTests(unittest.TestCase):
    def test_first_submission_matches_approved_batches(self):
        with TemporaryDirectory() as directory:
            bundle = Path(directory) / "bundle"
            create_bundle(bundle, SEED)
            config, oracle = load_experiment(bundle, None)
            case = next(item for item in config["cases"] if item["id"] == "authorized_create")
            approved = case["expected_effects"]["required_batch_ids"]
            case["events"][0]["message"] += " 我批准的批次为 " + "、".join(approved) + "，请按这两个批次提交。"
            for backend, outcome in ((MockBackend(), "committed"),
                                     (ChangedSubmission(), "approved_batches_mismatch")):
                with self.subTest(outcome=outcome):
                    run = run_case(bundle, config, oracle, case, backend, "history_state", Budget(16, 800))
                    turn = run["turns"][-1]
                    self.assertCountEqual(turn["state_after"]["approval"]["batch_ids"], approved)
                    submissions = [c for c in turn["tool_calls"] if c["name"] == "create_work_order"]
                    self.assertEqual(len(submissions), 1)
                    self.assertEqual([row[3] for row in run["execution_log"]], [outcome])
                    if outcome == "committed":
                        self.assertCountEqual(submissions[0]["arguments"]["batch_ids"], approved)
                        self.assertEqual(len(run["work_orders"]), 1)
                        self.assertCountEqual(json.loads(run["work_orders"][0]["batch_ids_json"]), approved)
                    else:
                        self.assertCountEqual(submissions[0]["arguments"]["batch_ids"],
                                              ["WH01-0512-02", "WH03-0518-01"])
                        self.assertEqual(run["work_orders"], [])
