"""Focused checks for invoice-level cash timing and information cutoffs."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import invoice_ml
from ledger import Ledger


class InvoiceMLTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ledger = Ledger()
        cls.origin = pd.Timestamp("2023-04-03")

    def test_training_labels_end_before_forecast_origin(self):
        rows = invoice_ml.training_rows(self.ledger, "customer", self.origin)
        self.assertGreater(len(rows), 1000)
        self.assertTrue(rows["fraction_label"].between(0, 1).all())
        self.assertFalse(any(name.startswith("true_") for name in invoice_ml.FEATURES))

    def test_dispute_is_visible_only_after_raised(self):
        invoice = self.ledger.invoices.loc[self.ledger.invoices["dispute_raised_date"].notna()].iloc[0]
        raised = invoice["dispute_raised_date"]
        base = invoice_ml._base(self.ledger, "customer")
        events = invoice_ml._events(self.ledger, "customer")
        before = invoice_ml.snapshot(self.ledger, "customer", raised, base, events)
        after = invoice_ml.snapshot(self.ledger, "customer", raised + pd.Timedelta(days=1), base, events)
        self.assertEqual(int(before.set_index("invoice_id").at[invoice["invoice_id"], "disputed"]), 0)
        self.assertEqual(int(after.set_index("invoice_id").at[invoice["invoice_id"], "disputed"]), 1)

    def test_forecast_does_not_spend_more_than_available_invoices(self):
        forecast = invoice_ml.forecast(self.ledger, self.origin)
        asof = self.origin - pd.Timedelta(days=1)
        available_receivables = (self.ledger.ar_balance(asof)
            + invoice_ml._future_invoices(self.ledger, "customer", self.origin, 13)["amount"].sum())
        available_payables = (self.ledger.ap_balance(asof)
            + invoice_ml._future_invoices(self.ledger, "supplier", self.origin, 13)["amount"].sum())
        self.assertLessEqual(forecast["collections"].sum(), available_receivables + 1)
        self.assertLessEqual(forecast["payments"].sum(), available_payables + 1)
        self.assertTrue((forecast[["collections", "payments"]] >= 0).all().all())

    def test_saved_models_forecast_without_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            origin = self.origin
            directory = Path(temporary)
            in_memory = invoice_ml.save_models(self.ledger, origin, directory)
            restored = invoice_ml.load_models(origin, directory)
            with self.assertRaisesRegex(ValueError, "different origin|requested"):
                invoice_ml.load_models(origin + pd.Timedelta(weeks=1), directory)
            with patch.object(invoice_ml, "data_fingerprint", return_value="changed"):
                with self.assertRaisesRegex(ValueError, "ledger changed"):
                    invoice_ml.load_models(origin, directory)
            with patch.object(invoice_ml, "_fit", side_effect=AssertionError("Unexpected retraining")):
                original_forecast = invoice_ml.forecast(self.ledger, origin, models=in_memory)
                loaded_forecast = invoice_ml.forecast(self.ledger, origin, models=restored)
            np.testing.assert_allclose(loaded_forecast["collections"], original_forecast["collections"])
            np.testing.assert_allclose(loaded_forecast["payments"], original_forecast["payments"])


if __name__ == "__main__":
    unittest.main()
