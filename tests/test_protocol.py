import copy
import os
import unittest
from pathlib import Path

from ectr import FIELD, PROMPT, check_tokens, processor_for, read_rows, supervision, validate
from metrics import calculate_metrics, extract_closer_to_completion as parse
from evaluate_pretrained_fixed import perturbation


def example(rid, a, b, label):
    def image(n, slot):
        return dict(type="image", image_id=slot, image=f"testset/1/77/Lift_/{n:05d}.jpg")
    prompt = dict(type="text", text=PROMPT.format(task="Lift."))
    target = {"spatial details": "img1: It is here.\nimg2: Shelf.", "reason": "Look at img1.\nA change.",
              FIELD: label}
    return dict(sample_id=rid, messages=[dict(role="user", content=[image(a, "img1"), image(b, "img2"),
                                                                   prompt])], target=target)


ROWS = [example("f", 1, 2, "img2"), example("b", 2, 1, "img1"),
        example("e", 3, 3, "equal"), example("u", 3, 4, "img2")]


class MetricsTests(unittest.TestCase):
    def test_strict_label(self):
        for text in ("img1: here.\nimg2: there.", "closer to completion: img1 or img2",
                     "reason: img1", "closer to completion: equal\ncloser to completion: img2",
                     "closer to completion: img12", "img1 / img2", "closer to completion: [img1/img2/equal]."):
            self.assertEqual(parse(text), "")
        self.assertEqual(parse("closer to completion: img1, because img2 is farther away."), "img1")
        self.assertEqual(parse("reason: img1\n**closer to completion:**\nImage 2."), "img2")
        self.assertEqual(parse("Equal"), "equal")

    def test_order_and_denominators(self):
        pred = dict(f="img2", b="img1", u="", e="img2")
        m = calculate_metrics(ROWS, pred)
        self.assertEqual(m["overall"]["percent"], 50)
        self.assertEqual(m["gap_pp"], 50)
        self.assertEqual(m["invalid"], 1)
        self.assertEqual(m["pc"]["percent"], 100)
        self.assertEqual(m["unpaired_dynamic_ids"], ["u"])
        self.assertEqual(m["equal_rate"]["all_dynamic"]["total"], 3)
        pred["b"] = "equal"
        m = calculate_metrics(ROWS, pred)
        self.assertEqual(m["pc"]["percent"], 0)
        self.assertEqual(m["equal_rate"]["backward"]["percent"], 100)
        self.assertEqual(m["equal_rate"]["paired_queries"]["percent"], 50)
        del pred["u"]
        with self.assertRaises(ValueError):
            calculate_metrics(ROWS, pred)

    def test_task_specific_pairs(self):
        rows = copy.deepcopy(ROWS[:2])
        rows[0]["messages"][0]["content"][-1]["text"] = PROMPT.format(task="Different.")
        self.assertIsNone(calculate_metrics(rows, dict(f="img2", b="img1"))["pc"]["percent"])

    def test_invalid_data(self):
        validate({"test": ROWS}, ".", False)
        with self.assertRaisesRegex(ValueError, "overlap"):
            validate({"train": ROWS[:1], "test": ROWS[1:]}, ".", False)
        with self.assertRaises(ValueError):
            validate({"test": [example("x", 1, 2, "equal")]}, ".", False)
        with self.assertRaises(ValueError):
            validate({"train": ROWS + ROWS}, ".", False)

    def test_probes(self):
        from PIL import Image
        im = Image.new("RGB", (56, 56), (80, 90, 100))
        for kind in ("brightness", "crop", "gaussian", "jpeg"):
            fn = perturbation(kind, 4)
            self.assertEqual(fn(im, "s").size, im.size)
            self.assertEqual(fn(im, "s").tobytes(), fn(im, "s").tobytes())

    @unittest.skipUnless(os.getenv("ECTR_DIR"), "Set ECTR_DIR for rebuilt split checks")
    def test_rebuilt(self):
        root = Path(os.environ["ECTR_DIR"])
        rows = read_rows([root / "test.json"])
        m = calculate_metrics(rows, {r["sample_id"]: "" for r in rows}, root / "pairs.csv")
        self.assertEqual(m["invalid"], 843)
        self.assertEqual(m["pc"]["total"], 319)
        self.assertEqual(len(m["unpaired_dynamic_ids"]), 2)
        self.assertEqual([m["class_accuracy"][l]["total"] for l in ("img1", "img2", "equal")], [319,321,203])
        self.assertEqual([m["gap_groups"][g]["pc"]["total"] for g in ("short","medium","long")], [107,107,105])


class TrainingTests(unittest.TestCase):
    def test_gradient_and_padding(self):
        import torch
        from train_mixed_3class_lora import weighted_loss
        logits = torch.zeros((2, 6, 2), requires_grad=True)
        labels = torch.tensor([[-100, -100, 1, 0, 0, -100], [-100, 0, 1, -100, -100, -100]])
        weights = torch.tensor([[0., 0, 1, 3, 10, 0], [0., 1, 1, 0, 0, 0]])
        loss = weighted_loss(logits, labels, weights)
        loss.backward()
        grad = logits.grad[:, :, 0].abs()
        torch.testing.assert_close(grad[0] * 56, torch.tensor([0., 1, 3, 10, 0, 0]))
        torch.testing.assert_close(grad[1] * 8, torch.tensor([1., 1, 0, 0, 0, 0]))
        with self.assertRaises(ValueError):
            weighted_loss(logits, labels, 0 * weights)

    def test_default_schedule(self):
        from train_mixed_3class_lora import STAGES, parser
        args = parser().parse_args([])
        self.assertEqual(args.gradient_accumulation_steps * args.batch_size, 128)
        self.assertEqual([v[:2] for v in STAGES.values()][:3], [(3,5e-5), (6,3e-5), (6,1.5e-5)])
        self.assertEqual(STAGES["uniform"], STAGES["weighted-cot"])

    @unittest.skipUnless(os.getenv("QWEN_DIR"), "Set QWEN_DIR for Qwen tokenizer checks")
    def test_real_tokenizer(self):
        proc = processor_for(os.environ["QWEN_DIR"])
        tok = proc.tokenizer
        self.assertEqual(check_tokens(tok, ROWS), 4)
        for row in ROWS:
            target = row["target"]
            a, w = supervision(tok, target, "spatial-details")
            self.assertEqual(tok.decode(a), "spatial details: " + target["spatial details"])
            self.assertEqual(set(w), {1})
            b, w = supervision(tok, target, "full-cot")
            self.assertEqual(set(w), {1})
            self.assertEqual((b,w), supervision(tok, target, "uniform"))
            c, w = supervision(tok, target, "weighted-cot")
            self.assertEqual(c, b)
            self.assertEqual(set(w), {1,3,10})
            self.assertEqual(w[-1], 1)
        with self.assertRaises(ValueError):
            supervision(tok, dict(ROWS[0]["target"], reason=""), "weighted-cot")


if __name__ == "__main__":
    unittest.main()
