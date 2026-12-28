"""Unit tests for template routing, merge, and the vision token budget."""
import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from app.config import settings
from app.main import app
from app.core.extract.budget import (
    ContextOverflow,
    cap_image_dpi,
    encode_image_for_request,
    image_token_count,
    template_token_count,
)
from app.core.extract.client import template_to_json_schema
from app.core.extract.parse import invoice_is_empty, safe_parse_json
from app.core.extract.examples import (
    classifier_examples,
    example_image_tokens,
    id_card_examples,
    invoice_example_tokens,
    invoice_examples,
)
from app.core.extract.templates import CLASS_LABELS, exact_label, load_registry
from app.core.merge.assemble import assemble_document
from app.core.merge.pages import (
    clean_section_name,
    merge_pages,
    normalize_massara_invoice,
    same_section,
    section_key,
)


class LabelTests(unittest.TestCase):
    def test_exact_labels(self):
        self.assertEqual(exact_label("invoice"), "invoice")
        self.assertEqual(exact_label("medicine_details"), "medicine_details")
        self.assertEqual(exact_label("discharge_sheet"), "discharge_sheet")
        self.assertEqual(exact_label("other_document"), "other_document")
        self.assertEqual(exact_label("id_card"), "other_document")

    def test_prose_is_not_an_invoice(self):
        prose = (
            "invoice (contains itemized medical services, prices, and receipt numbers) "
            "OR medicine_details OR discharge_sheet OR other_document"
        )
        self.assertEqual(exact_label(prose), "other_document")
        self.assertEqual(exact_label("Invoice"), "other_document")
        self.assertEqual(exact_label("invoice "), "other_document")


class RegistryTests(unittest.TestCase):
    def test_janzour_file(self):
        registry = load_registry()
        self.assertEqual(registry.names, ["janzour", "massara", "musafat", "safwa"])
        safwa_invoice = dict(registry.get("safwa")["invoice"])
        janzour_invoice = dict(registry.get("janzour")["invoice"])
        self.assertIn("horizontal row borders", safwa_invoice.pop("instructions"))
        self.assertIn("صافي السعر", janzour_invoice.pop("instructions"))
        self.assertEqual(set(safwa_invoice), set(janzour_invoice))
        self.assertIsNone(janzour_invoice["room"]["number"])
        self.assertIsNone(janzour_invoice["run_date"])
        self.assertIsNone(janzour_invoice["user"])
        self.assertIsNone(janzour_invoice["summary"]["total"]["value"])
        self.assertIsNone(janzour_invoice["sections"][0]["section_total"]["net_price"])
        self.assertIsNone(safwa_invoice["run_date"])
        self.assertIsNone(safwa_invoice["user"])
        self.assertIsNone(safwa_invoice["summary"]["total"]["value"])
        self.assertIsNone(safwa_invoice["sections"][0]["section_total"]["net_price"])
        self.assertEqual(registry.get("safwa")["id_card"], registry.get("janzour")["id_card"])
        self.assertEqual(
            registry.get("safwa")["classify"]["document_type"],
            registry.get("massara")["classify"]["document_type"],
        )
        self.assertEqual(
            registry.get("safwa")["classify"]["instructions"],
            "If the title at the top contains فاتورة رقم, إيصال رقم, or إيصال تفصيلي رقم followed by a number, choose outpatient_invoice. If the title is كشف تفاصيل الخدمات and has no invoice number, choose inpatient_invoice. Classify every other type of image that is not like the invoices in the examples (such as وصفة طبية, prescriptions, lab results, or medical forms) as other_document.",
        )
        self.assertNotIn("instructions", registry.get("massara")["classify"])
        invoice = registry.get("janzour")["invoice"]
        outpatient = registry.get("safwa")["outpatient_invoice"]
        self.assertIn("Return null", outpatient["instructions"])
        self.assertEqual(outpatient["invoice_number"], "verbatim-string")
        self.assertIsNone(outpatient["print_date"])
        self.assertIsNone(outpatient["patient"]["status"])
        self.assertIsNone(outpatient["room"]["number"])
        self.assertIsNone(outpatient["user"])
        self.assertNotIn("summary", outpatient)
        item = outpatient["sections"][0]["items"][0]
        self.assertIsNone(item["code"])
        self.assertIsNone(item["date"])
        self.assertIsNone(item["time"])
        self.assertEqual(item["unit_price"], 0.0)
        self.assertNotIn("patient_share", item)
        self.assertEqual(set(outpatient["patient"]), set(invoice["patient"]))
        self.assertEqual(invoice["patient"]["admission_no"], "verbatim-string")
        self.assertIn("card_number", registry.get("janzour")["id_card"])
        self.assertIn("validity_period", registry.get("janzour")["id_card"])
        self.assertEqual(
            registry.get("janzour")["classify"]["document_type"],
            list(CLASS_LABELS),
        )

    def test_massara_template(self):
        registry = load_registry()
        invoice = registry.get("massara")["invoice"]
        self.assertEqual(invoice["patient"]["file_number"], "verbatim-string")
        self.assertEqual(invoice["receipt"]["receipt_number"], "verbatim-string")
        self.assertIsNone(invoice["summary"]["total"])
        self.assertNotIn("doctor_invoice", registry.get("massara"))
        id_card = registry.get("massara")["id_card"]
        self.assertIsNone(id_card["beneficiary_name"])
        self.assertEqual(set(id_card), set(registry.get("janzour")["id_card"]))
        outpatient = registry.get("massara")["outpatient_invoice"]
        self.assertEqual(outpatient["summary"]["total"], 0.0)
        self.assertNotIn("specialize", outpatient["sections"][0]["items"][0])
        self.assertEqual(
            registry.get("massara")["classify"]["document_type"],
            [
                "inpatient_invoice",
                "outpatient_invoice",
                "other_document",
            ],
        )
        musafat = registry.get("musafat")
        massara = registry.get("massara")
        self.assertEqual(
            musafat["invoice"]["receipt"]["receipt_number"],
            "verbatim-string. The digits printed after إيصال رقم. Copy them. Do not return null.",
        )
        musafat_invoice = json.loads(json.dumps(musafat["invoice"]))
        musafat_invoice["receipt"]["receipt_number"] = "verbatim-string"
        self.assertIn("Return null for any field not printed", musafat_invoice.pop("instructions"))
        massara_invoice = json.loads(json.dumps(massara["invoice"]))
        self.assertEqual(
            massara_invoice.pop("instructions"),
            "Output every printed table row, even when stamped over or when consecutive rows repeat the same code, description, and price. Never skip or merge rows. Start a new section whenever a printed section header row appears in the table. Use null for section_name only for rows at the top of a continuation page before the first section header on that page. Do not invent section names not printed in the table, do not output empty sections, and do not copy a section or its rows into another section.",
        )
        self.assertEqual(set(musafat_invoice), set(massara_invoice))
        self.assertIsNone(musafat_invoice["stay"]["admission_date"])
        self.assertIsNone(musafat_invoice["stay"]["discharge_date"])
        self.assertIsNone(musafat_invoice["sections"][0]["items"][0]["description"])
        self.assertIsNone(musafat_invoice["sections"][0]["items"][0]["english_description"])
        musafat_outpatient = musafat["outpatient_invoice"]
        self.assertIn("unit column", musafat_outpatient["instructions"])
        self.assertIsNone(musafat_outpatient["hospital_name"])
        self.assertIsNone(musafat_outpatient["patient"]["company"])
        self.assertIsNone(musafat_outpatient["stay"]["admission_date"])
        self.assertIsNone(musafat_outpatient["sections"][0]["section_name"])
        self.assertEqual(musafat["classify"], massara["classify"])
        self.assertIsNone(outpatient["patient"]["relationship"])
        self.assertIsNone(outpatient["stay"]["admission_date"])
        self.assertIsNone(outpatient["stay"]["discharge_date"])
        self.assertIsNone(outpatient["summary"]["paid"])
        self.assertIsNone(outpatient["summary"]["remaining"])
        self.assertIsNone(outpatient["sections"][0]["items"][0]["english_description"])
        self.assertIn("barcode sticker", outpatient["instructions"])
        self.assertEqual(musafat["id_card"], massara["id_card"])

    def test_missing_key_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "index.json").write_text('["clinic"]', encoding="utf-8")
            (root / "clinic.json").write_text('{"invoice": {}}', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_registry(root)


class MergeTests(unittest.TestCase):
    def test_same_admission_appends_sections_and_keeps_later_summary(self):
        pages = [
            {
                "page": 1,
                "data": {
                    "patient": {"admission_no": "EP1", "medical_no": "U1", "name": "A"},
                    "sections": [{"section_name": "كشف 20.00", "items": [{"code": "A"}]}],
                    "summary": {"net": {"value": 1}},
                },
            },
            {
                "page": 2,
                "data": {
                    "patient": {"admission_no": "EP1", "medical_no": "U1"},
                    "sections": [{"section_name": "كشف", "items": [{"code": "B"}]}],
                    "summary": {"net": {"value": 9}},
                },
            },
        ]
        merged = merge_pages(pages)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["pages"], [1, 2])
        self.assertEqual(len(merged[0]["sections"]), 1)
        self.assertEqual(merged[0]["sections"][0]["section_name"], "كشف")
        self.assertEqual([item["code"] for item in merged[0]["sections"][0]["items"]], ["A", "B"])
        self.assertEqual(merged[0]["summary"]["net"]["value"], 9)
        self.assertEqual(clean_section_name("كشف 20.00 0.00 20.00"), "كشف")

    def test_section_key_collapses_arabic_spelling_variants(self):
        self.assertEqual(section_key("الأشعة"), section_key("الاشعة"))
        self.assertEqual(section_key("الأشعة"), "الاشعه")
        self.assertEqual(section_key("الصّيدلية"), section_key("الصيدليه"))
        self.assertTrue(same_section("الأشعة", "الاشعة"))
        self.assertFalse(same_section("الأشعة", "المختبر"))

    def test_arabic_spelling_variants_merge_across_pages(self):
        pages = [
            {
                "page": 1,
                "data": {
                    "patient": {"admission_no": "EP1", "medical_no": "U1"},
                    "sections": [{"section_name": "الأشعة", "items": [{"code": "A"}]}],
                },
            },
            {
                "page": 2,
                "data": {
                    "patient": {"admission_no": "EP1", "medical_no": "U1"},
                    "sections": [{"section_name": "الاشعة", "items": [{"code": "B"}]}],
                },
            },
        ]
        merged = merge_pages(pages)
        self.assertEqual(len(merged[0]["sections"]), 1)
        self.assertEqual(merged[0]["sections"][0]["section_name"], "الأشعة")
        self.assertEqual([item["code"] for item in merged[0]["sections"][0]["items"]], ["A", "B"])

    def test_fuzzy_merge_only_at_page_boundary(self):
        pages = [
            {
                "page": 1,
                "data": {
                    "patient": {"admission_no": "EP1", "medical_no": "U1"},
                    "sections": [
                        {"section_name": "الأشعة", "items": [{"code": "A"}]},
                        {"section_name": "الأشع", "items": [{"code": "B"}]},
                    ],
                },
            },
            {
                "page": 2,
                "data": {
                    "patient": {"admission_no": "EP1", "medical_no": "U1"},
                    "sections": [{"section_name": "الأشع", "items": [{"code": "C"}]}],
                },
            },
        ]
        merged = merge_pages(pages)
        # Within page 1, near-miss titles stay separate; across the page break they merge.
        self.assertEqual(len(merged[0]["sections"]), 2)
        self.assertEqual([item["code"] for item in merged[0]["sections"][0]["items"]], ["A"])
        self.assertEqual([item["code"] for item in merged[0]["sections"][1]["items"]], ["B", "C"])

    def test_sandwiched_misread_ids_merge_into_neighbors(self):
        pages = [
            {
                "page": 6,
                "data": {
                    "patient": {
                        "admission_no": "EP250053055",
                        "medical_no": "U2500055368",
                        "name": "A",
                    },
                    "sections": [{"section_name": "أدوية و مستلزمات طبية", "items": [{"code": "P6"}]}],
                },
            },
            {
                "page": 7,
                "data": {
                    "patient": {
                        "admission_no": "EP250053055",
                        "medical_no": "U25000553368",
                        "name": "A",
                    },
                    "sections": [{"section_name": "أدوية و مستلزمات طبية", "items": [{"code": "P7"}]}],
                },
            },
            {
                "page": 8,
                "data": {
                    "patient": {
                        "admission_no": "EP250053055",
                        "medical_no": "U2500055368",
                        "name": "A",
                    },
                    "sections": [{"section_name": "أدوية و مستلزمات طبية", "items": [{"code": "P8"}]}],
                },
            },
        ]
        merged = merge_pages(pages)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["pages"], [6, 7, 8])
        self.assertEqual(merged[0]["patient"]["medical_no"], "U2500055368")
        self.assertEqual(
            [item["code"] for item in merged[0]["sections"][0]["items"]],
            ["P6", "P7", "P8"],
        )

    def test_different_neighbor_ids_are_not_sandwiched(self):
        pages = [
            {
                "page": 1,
                "data": {
                    "patient": {"admission_no": "EP1", "medical_no": "U1"},
                    "sections": [{"section_name": "A", "items": [{"code": "1"}]}],
                },
            },
            {
                "page": 2,
                "data": {
                    "patient": {"admission_no": "EP2", "medical_no": "U2"},
                    "sections": [{"section_name": "B", "items": [{"code": "2"}]}],
                },
            },
            {
                "page": 3,
                "data": {
                    "patient": {"admission_no": "EP3", "medical_no": "U3"},
                    "sections": [{"section_name": "C", "items": [{"code": "3"}]}],
                },
            },
        ]
        merged = merge_pages(pages)
        self.assertEqual(len(merged), 3)

    def test_massara_renames_receipt_number_and_merges_on_file_and_invoice(self):
        page = normalize_massara_invoice({
            "patient": {"file_number": "1105839"},
            "receipt": {"receipt_number": "754425", "receipt_date": "25.04.2025"},
            "sections": [{"section_name": "تحليل", "items": [{"code": "A"}]}],
        })
        self.assertNotIn("receipt_number", page["receipt"])
        self.assertEqual(page["receipt"]["invoice_number"], "754425")

        pages = [
            {
                "page": 1,
                "data": {
                    "patient": {"file_number": "1105839"},
                    "receipt": {"invoice_number": "754425"},
                    "sections": [{"section_name": "تحليل", "items": [{"code": "A"}]}],
                },
            },
            {
                "page": 2,
                "data": {
                    "patient": {"file_number": "1105839"},
                    "receipt": {"invoice_number": "754425"},
                    "sections": [{"section_name": "تحليل", "items": [{"code": "B"}]}],
                },
            },
            {
                "page": 3,
                "data": {
                    "patient": {"file_number": "1105839"},
                    "receipt": {"invoice_number": "1032754"},
                    "sections": [{"section_name": "البيانات", "items": [{"code": "C"}]}],
                    "summary": {"total": 10},
                },
            },
        ]
        merged = merge_pages(pages, template="massara")
        self.assertEqual(merge_pages(pages, template="musafat"), merged)
        self.assertEqual(len(merged), 2)
        by_invoice = {
            (doc.get("receipt") or {}).get("invoice_number"): doc
            for doc in merged
        }
        self.assertEqual(by_invoice["754425"]["pages"], [1, 2])
        self.assertEqual(
            [item["code"] for item in by_invoice["754425"]["sections"][0]["items"]],
            ["A", "B"],
        )
        self.assertEqual(by_invoice["1032754"]["pages"], [3])
        self.assertEqual(by_invoice["1032754"]["summary"]["total"], 10)

    def test_blank_inpatient_continuation_joins_previous_section(self):
        pages = [
            {
                "page": 4,
                "document_type": "invoice",
                "data": {
                    "patient": {"file_number": "450633"},
                    "receipt": {"invoice_number": "24422"},
                    "sections": [
                        {"section_name": "خدمات أخرى", "items": [{"code": "A"}]},
                        {"section_name": "خدمات إيوائية", "items": [{"code": "B"}]},
                    ],
                },
            },
            {
                "page": 5,
                "document_type": "invoice",
                "data": {
                    "patient": {"file_number": "450633"},
                    "receipt": {"invoice_number": "24422"},
                    "sections": [
                        {"section_name": None, "items": [{"code": "C"}], "section_total": {"net_price": 30}},
                        {"section_name": "عمليات جراحية", "items": [{"code": "D"}]},
                    ],
                },
            },
        ]
        for template in ("massara", "musafat"):
            merged = merge_pages(pages, template=template)
            self.assertEqual(len(merged), 1)
            self.assertNotIn("_document_type", merged[0])
            sections = merged[0]["sections"]
            self.assertEqual([section["section_name"] for section in sections], ["خدمات أخرى", "خدمات إيوائية", "عمليات جراحية"])
            self.assertEqual([item["code"] for item in sections[1]["items"]], ["B", "C"])
            self.assertEqual(sections[1]["section_total"]["net_price"], 30)

        outpatient = [
            {**pages[0], "document_type": "outpatient_invoice"},
            {**pages[1], "document_type": "outpatient_invoice"},
        ]
        kept = merge_pages(outpatient, template="musafat")
        self.assertEqual(
            [section["section_name"] for section in kept[0]["sections"]],
            ["خدمات أخرى", "خدمات إيوائية", "", "عمليات جراحية"],
        )

    def test_empty_sections_dropped_and_massara_section_totals_recomputed(self):
        pages = [
            {
                "page": 1,
                "document_type": "invoice",
                "data": {
                    "patient": {"file_number": "1105839"},
                    "receipt": {"invoice_number": "754425"},
                    "sections": [
                        {
                            "section_name": "تحاليل طبية",
                            "items": [{"code": "A", "net_price": 15.0}, {"code": "B", "net_price": 24.0}],
                            "section_total": {"net_price": 999.0},
                        },
                        {
                            "section_name": "شكاوى و ملاحظات",
                            "items": [],
                            "section_total": {"net_price": 0.0},
                        },
                    ],
                },
            },
            {
                "page": 2,
                "document_type": "invoice",
                "data": {
                    "patient": {"file_number": "1105839"},
                    "receipt": {"invoice_number": "754425"},
                    "sections": [
                        {
                            "section_name": None,
                            "items": [{"code": "C", "net_price": 10.5}],
                            "section_total": {"net_price": 500.0},
                        },
                    ],
                },
            },
        ]
        merged = merge_pages(pages, template="massara")
        self.assertEqual(len(merged), 1)
        sections = merged[0]["sections"]
        self.assertEqual([s["section_name"] for s in sections], ["تحاليل طبية"])
        self.assertEqual(sections[0]["section_total"]["net_price"], 49.5)

    def test_massara_medicine_codes_split_from_inpatient_section(self):
        pages = [
            {
                "page": 4,
                "document_type": "invoice",
                "data": {
                    "patient": {"file_number": "1105839"},
                    "receipt": {"invoice_number": "754425"},
                    "sections": [
                        {
                            "section_name": "خدمات إيوائية",
                            "items": [{"code": "316203", "net_price": 60.0}],
                            "section_total": {"net_price": 60.0},
                        }
                    ],
                },
            },
            {
                "page": 5,
                "document_type": "invoice",
                "data": {
                    "patient": {"file_number": "1105839"},
                    "receipt": {"invoice_number": "754425"},
                    "sections": [
                        {
                            "section_name": None,
                            "items": [
                                {"code": "316206", "net_price": 378.0},
                                {"code": "321", "date": "19.04.2025", "time": "18:09", "net_price": 1463.0},
                                {"code": "322", "date": "19.04.2025", "time": "16:33", "net_price": 815.0},
                            ],
                            "section_total": {"net_price": 2656.0},
                        },
                        {
                            "section_name": None,
                            "items": [
                                {"code": "322", "date": "19.04.2025", "time": "16:33", "net_price": 815.0},
                            ],
                            "section_total": {"net_price": 815.0},
                        },
                    ],
                },
            },
        ]
        merged = merge_pages(pages, template="massara")
        sections = merged[0]["sections"]
        self.assertEqual([s["section_name"] for s in sections], ["خدمات إيوائية", "أدوية ومستلزمات"])
        self.assertEqual([i["code"] for i in sections[0]["items"]], ["316203", "316206"])
        self.assertEqual(sections[0]["section_total"]["net_price"], 438.0)
        self.assertEqual([i["code"] for i in sections[1]["items"]], ["321", "322"])
        self.assertEqual(sections[1]["section_total"]["net_price"], 2278.0)

    def test_safwa_keeps_inpatient_and_outpatient_apart(self):
        patient = {"admission_no": "IP2500001615", "medical_no": "U2200036133"}
        pages = [
            {
                "page": 3,
                "document_type": "outpatient_invoice",
                "data": {
                    "patient": patient,
                    "invoice_number": "FI2500001740",
                    "sections": [{"section_name": "حالة مستشفى", "items": [{"code": "A"}]}],
                },
            },
            {
                "page": 4,
                "document_type": "inpatient_invoice",
                "data": {
                    "patient": patient,
                    "sections": [{"section_name": "كشف", "items": [{"code": "B"}]}],
                },
            },
            {
                "page": 5,
                "document_type": "inpatient_invoice",
                "data": {
                    "patient": patient,
                    "sections": [{"section_name": "كشف", "items": [{"code": "C"}]}],
                },
            },
        ]
        merged = merge_pages(pages, template="safwa")
        self.assertEqual(len(merged), 2)
        by_type = {doc["document_type"]: doc for doc in merged}
        self.assertEqual(by_type["outpatient_invoice"]["pages"], [3])
        self.assertEqual(by_type["inpatient_invoice"]["pages"], [4, 5])
        self.assertEqual(
            [item["code"] for item in by_type["inpatient_invoice"]["sections"][0]["items"]],
            ["B", "C"],
        )
        self.assertEqual(len(merge_pages(pages)), 1)

        sandwiched = [
            {
                "page": 1,
                "document_type": "inpatient_invoice",
                "data": {"patient": patient, "sections": [{"section_name": "كشف", "items": [{"code": "A"}]}]},
            },
            {
                "page": 2,
                "document_type": "outpatient_invoice",
                "data": {
                    "patient": {"admission_no": "IP9", "medical_no": "U9"},
                    "invoice_number": "RG1",
                    "sections": [{"section_name": "إيصال", "items": [{"code": "B"}]}],
                },
            },
            {
                "page": 3,
                "document_type": "inpatient_invoice",
                "data": {"patient": patient, "sections": [{"section_name": "كشف", "items": [{"code": "C"}]}]},
            },
        ]
        split = merge_pages(sandwiched, template="safwa")
        self.assertEqual(len(split), 2)
        outpatient_doc = next(doc for doc in split if doc["document_type"] == "outpatient_invoice")
        self.assertEqual(outpatient_doc["pages"], [2])
        self.assertEqual(outpatient_doc["patient"]["admission_no"], "IP9")

        # Separate outpatient receipts for the same patient/visit stay apart.
        two_receipts = [
            {
                "page": 1,
                "document_type": "outpatient_invoice",
                "data": {
                    "patient": {"admission_no": "OP2500090509", "medical_no": "U2111007156"},
                    "invoice_number": "RG2500172187",
                    "sections": [{"section_name": "خدمات طوارئ", "items": [{"code": "A"}]}],
                },
            },
            {
                "page": 2,
                "document_type": "outpatient_invoice",
                "data": {
                    "patient": {"admission_no": "OP2500090509", "medical_no": "U2111007156"},
                    "invoice_number": "RG2500172186",
                    "sections": [{"section_name": "الصيدلية", "items": [{"code": "B"}]}],
                },
            },
        ]
        separate = merge_pages(two_receipts, template="safwa")
        self.assertEqual(len(separate), 2)
        self.assertEqual(
            [doc["invoice_number"] for doc in separate],
            ["RG2500172187", "RG2500172186"],
        )

    def test_janzour_repairs_unit_price_read_into_net_price(self):
        pages = [
            {
                "page": 3,
                "document_type": "invoice",
                "data": {
                    "patient": {"admission_no": "EP250014935", "medical_no": "U2500015966"},
                    "sections": [
                        {
                            "section_name": "أدوية و مستلزمات طبية",
                            "items": [
                                {
                                    "code": "IV000000014",
                                    "quantity": 2,
                                    "net_price": 10.64,
                                    "patient_share": 0.0,
                                    "payer_share": 21.28,
                                },
                                {
                                    "code": "SYR00000013",
                                    "quantity": 5,
                                    "net_price": 0.87,
                                    "patient_share": 0.0,
                                    "payer_share": 4.37,
                                },
                                {
                                    "code": "CL022000016",
                                    "quantity": 1,
                                    "net_price": 17.25,
                                    "patient_share": 0.0,
                                    "payer_share": 17.25,
                                },
                            ],
                            "section_total": {"net_price": 42.9, "patient_share": 0.0, "payer_share": 42.9},
                        }
                    ],
                },
            }
        ]
        merged = merge_pages(pages, template="janzour")
        items = merged[0]["sections"][0]["items"]
        self.assertEqual([item["net_price"] for item in items], [21.28, 4.37, 17.25])


class AssembleTests(unittest.TestCase):
    def test_passport_pages_are_omitted(self):
        payload = assemble_document({
            "1": {"kind": "skipped", "page": 1, "reason": "passport_only"},
            "2": {
                "kind": "id_cards",
                "page": 2,
                "cards": [{"page": 2, "source": "detector", "data": {"card_number": "ACA-1"}}],
            },
            "3": {"kind": "other", "page": 3, "document_type": "medicine_details"},
            "4": {
                "kind": "invoice",
                "page": 4,
                "data": {"patient": {"admission_no": "EP1", "medical_no": "U1"}, "sections": []},
            },
        })
        self.assertEqual(len(payload["invoices"]), 1)
        self.assertEqual(payload["id_cards"][0]["source"], "detector")
        self.assertEqual(payload["other_pages"], [{"page": 3, "document_type": "medicine_details"}])
        self.assertEqual(
            [item.get("kind") for item in payload["raw_pages"]],
            ["skipped", "id_cards", "other", "invoice"],
        )
        self.assertEqual(payload["raw_pages"][1]["cards"][0]["data"]["card_number"], "ACA-1")
        self.assertEqual(payload["raw_pages"][3]["data"]["patient"]["admission_no"], "EP1")
        self.assertNotIn("passport", str(payload["invoices"]))

    def test_empty_invoice_page_is_an_error_and_not_merged(self):
        payload = assemble_document({
            "1": {"kind": "error", "page": 1, "message": "empty invoice", "document_type": "invoice"},
            "2": {
                "kind": "invoice",
                "page": 2,
                "document_type": "invoice",
                "data": {"patient": {"admission_no": "EP1", "medical_no": "U1"}, "sections": []},
            },
        })
        self.assertEqual(payload["errors"], [{"page": 1, "message": "empty invoice"}])
        self.assertEqual([item["page"] for item in payload["raw_pages"]], [1, 2])
        self.assertEqual(len(payload["invoices"]), 1)
        self.assertEqual(payload["invoices"][0]["pages"], [2])


class BudgetTests(unittest.TestCase):
    def test_a4_page_fits_the_recorded_context(self):
        tokens = image_token_count(2480, 3508)
        self.assertEqual(tokens, 8580)
        self.assertLess(tokens + settings.MAX_TOKENS_INVOICE, settings.VLLM_MAX_MODEL_LEN)

    def test_classifier_examples_fit_16k(self):
        examples = classifier_examples("janzour")
        labels = [item.label for item in examples]
        self.assertEqual(labels, [
            "discharge_sheet",
            "invoice",
            "invoice",
            "other_document",
            "other_document",
            "other_document",
        ])
        self.assertTrue(set(labels) <= set(CLASS_LABELS))
        classify = load_registry().get("janzour")["classify"]
        query = image_token_count(1654, 1169)
        packed = (
            example_image_tokens("janzour")
            + query
            + template_token_count(classify)
            + settings.MAX_TOKENS_CLASSIFY
        )
        self.assertLessEqual(packed, 16384)
        self.assertEqual(classify["document_type"], list(CLASS_LABELS))
        massara = classifier_examples("massara")
        self.assertEqual(
            [item.label for item in massara],
            [
                "other_document",
                "outpatient_invoice",
                "inpatient_invoice",
                "other_document",
                "other_document",
                "other_document",
                "outpatient_invoice",
            ],
        )
        self.assertEqual(
            [item.label for item in classifier_examples("musafat")],
            [
                "other_document",
                "inpatient_invoice",
                "other_document",
                "other_document",
                "other_document",
                "outpatient_invoice",
                "other_document",
            ],
        )
        self.assertEqual(
            [item.label for item in classifier_examples("safwa")],
            [
                "other_document",
                "inpatient_invoice",
                "inpatient_invoice",
                "other_document",
                "other_document",
                "outpatient_invoice",
                "outpatient_invoice",
            ],
        )

    def test_invoice_example_fits_beside_a_full_page(self):
        examples = invoice_examples("janzour")
        self.assertEqual(len(examples), 1)
        self.assertEqual(examples[0].tokens, image_token_count(1240, 1753))
        output = json.loads(examples[0].output)
        self.assertEqual(output["user"], "kanz")
        self.assertEqual(len(output["sections"]), 2)
        invoice = load_registry().get("janzour")["invoice"]
        page_w = round(2480 * 250 / 300)
        page_h = round(3508 * 250 / 300)
        packed = (
            invoice_example_tokens("janzour")
            + image_token_count(page_w, page_h)
            + template_token_count(invoice)
            + settings.MAX_TOKENS_INVOICE
        )
        self.assertLessEqual(packed, settings.VLLM_MAX_MODEL_LEN)
        massara_invoices = invoice_examples("massara")
        self.assertEqual(len(massara_invoices), 4)
        self.assertEqual(
            [item.file for item in invoice_examples("massara", "invoice")],
            ["inpatient_invoice.jpg", "inpatient_invoice_continuation.jpg"],
        )
        self.assertEqual(
            [item.file for item in invoice_examples("massara", "outpatient_invoice")],
            ["outpatient_invoice_1.jpg", "outpatient_invoice_2.jpg"],
        )
        self.assertEqual(
            json.loads(massara_invoices[0].output)["sections"][0]["section_name"],
            "خدمات أخرى",
        )
        self.assertEqual(
            json.loads(massara_invoices[1].output)["patient"]["file_number"],
            "450633",
        )
        self.assertEqual(
            json.loads(massara_invoices[2].output)["patient"]["file_number"],
            "1121128",
        )
        outpatient2 = json.loads(massara_invoices[3].output)
        self.assertEqual(outpatient2["patient"]["file_number"], "1105839")
        self.assertEqual(outpatient2["patient"]["name"], "البشير محمد عبدالغفار")
        self.assertIsNone(outpatient2["patient"]["company"])
        musafat_invoices = invoice_examples("musafat")
        self.assertEqual(len(musafat_invoices), 3)
        self.assertEqual(
            [item.file for item in invoice_examples("musafat", "invoice")],
            ["inpatient_invoice.jpg", "inpatient_invoice_continuation.jpg"],
        )
        self.assertEqual(
            [item.file for item in invoice_examples("musafat", "outpatient_invoice")],
            ["outpatient_invoice_1.jpg"],
        )
        musafat_inpatient = json.loads(musafat_invoices[0].output)
        self.assertEqual(musafat_inpatient["hospital_name"], "AL MUASAFAT CLINIC")
        self.assertEqual(musafat_inpatient["sections"][0]["section_name"], "خدمات أخرى")
        musafat_outpatient = json.loads(musafat_invoices[2].output)
        self.assertEqual(musafat_outpatient["hospital_name"], "AL MUASAFAT CLINIC")
        self.assertIsNone(musafat_outpatient["patient"]["company"])
        musafat_schema = load_registry().get("musafat")["invoice"]
        for stage in ("invoice", "outpatient_invoice"):
            musafat_packed = (
                invoice_example_tokens("musafat", stage)
                + image_token_count(page_w, page_h)
                + template_token_count(musafat_schema)
                + settings.MAX_TOKENS_INVOICE
            )
            self.assertLessEqual(musafat_packed, settings.VLLM_MAX_MODEL_LEN)
        safwa_invoices = invoice_examples("safwa")
        self.assertEqual(len(safwa_invoices), 4)
        self.assertEqual(
            [item.file for item in invoice_examples("safwa", "invoice")],
            ["inpatient_invoice.jpg", "inpatient_invoice_2.jpg"],
        )
        self.assertEqual(
            [item.file for item in invoice_examples("safwa", "outpatient_invoice")],
            ["outpatient_invoice.jpg", "outpatient_invoice_1.jpg"],
        )
        safwa_inpatient = json.loads(safwa_invoices[0].output)
        self.assertEqual(safwa_inpatient["hospital_name"], "مستشفى الصفوة الدولي")
        self.assertEqual(safwa_inpatient["patient"]["admission_no"], "IP2500001595")
        self.assertIsNone(safwa_inpatient["summary"]["total"]["value"])
        safwa_inpatient_2 = json.loads(safwa_invoices[1].output)
        self.assertEqual(safwa_inpatient_2["summary"]["net"]["value"], 5709.04)
        outpatient = json.loads(safwa_invoices[2].output)
        self.assertEqual(outpatient["invoice_number"], "RG2500172090")
        self.assertEqual(outpatient["patient"]["admission_no"], "OP2500090469")
        self.assertEqual(outpatient["patient"]["medical_no"], "U2500005228")
        self.assertEqual(outpatient["sections"][0]["section_name"], "عيادة النساء مناوبات")
        self.assertEqual(outpatient["sections"][0]["items"][0]["code"], "SPE0000017")
        self.assertEqual(outpatient["sections"][0]["items"][0]["unit_price"], 25.0)
        self.assertEqual(outpatient["user"], "بشري.محمد")
        second = json.loads(safwa_invoices[3].output)
        self.assertEqual(second["invoice_number"], "FI2500001740")
        self.assertEqual(second["patient"]["admission_no"], "IP2500001615")
        self.assertEqual(second["patient"]["medical_no"], "U2200036133")
        self.assertEqual(second["sections"][0]["items"][0]["description"], "خدمات الإقامة والاعاشة")
        self.assertEqual(second["sections"][0]["section_total"]["net_price"], 5080.1)
        self.assertIsNone(second["user"])
        safwa_invoice_schema = load_registry().get("safwa")["invoice"]
        for stage in ("invoice", "outpatient_invoice"):
            safwa_packed = (
                invoice_example_tokens("safwa", stage)
                + image_token_count(page_w, page_h)
                + template_token_count(safwa_invoice_schema)
                + settings.MAX_TOKENS_INVOICE
            )
            self.assertLessEqual(safwa_packed, settings.VLLM_MAX_MODEL_LEN)
        massara_invoice = load_registry().get("massara")["invoice"]
        for stage in ("invoice", "outpatient_invoice"):
            massara_packed = (
                invoice_example_tokens("massara", stage)
                + image_token_count(page_w, page_h)
                + template_token_count(massara_invoice)
                + settings.MAX_TOKENS_INVOICE
            )
            self.assertLessEqual(massara_packed, settings.VLLM_MAX_MODEL_LEN)

    def test_id_card_example_matches_template(self):
        examples = id_card_examples("janzour")
        self.assertEqual(len(examples), 1)
        output = json.loads(examples[0].output)
        self.assertEqual(output["card_number"], "ACA-2501-02959-P03")
        self.assertEqual(output["validity_period"]["start_date"], "2025-02-17")
        schema = load_registry().get("janzour")["id_card"]
        self.assertEqual(set(output), set(schema))
        self.assertEqual(set(output["validity_period"]), set(schema["validity_period"]))
        self.assertEqual(len(id_card_examples("massara")), 1)
        self.assertEqual(
            [item.output for item in id_card_examples("musafat")],
            [item.output for item in id_card_examples("massara")],
        )
        self.assertEqual(
            [item.output for item in id_card_examples("safwa")],
            [item.output for item in id_card_examples("janzour")],
        )

    def test_dpi_above_250_is_reduced_to_250(self):
        from app.services.extract_worker import _max_dpi_for

        image = Image.new("RGB", (400, 800), "white")
        self.assertEqual(cap_image_dpi(image, 300).size, (333, 667))
        self.assertEqual(cap_image_dpi(image, 250).size, (400, 800))
        self.assertEqual(cap_image_dpi(image, 200).size, (400, 800))
        self.assertEqual(cap_image_dpi(image, 150).size, (400, 800))
        self.assertEqual(_max_dpi_for("classify"), 150)
        self.assertEqual(_max_dpi_for("invoice"), 250)
        self.assertEqual(_max_dpi_for("inpatient_invoice"), 250)
        self.assertEqual(_max_dpi_for("id_card"), 300)

    def test_shrink_and_refuse(self):
        original = settings.VLLM_MAX_MODEL_LEN
        image = Image.new("RGB", (800, 1200), "white")
        try:
            settings.VLLM_MAX_MODEL_LEN = 4096
            encoded = encode_image_for_request(image, {"document_type": ["invoice"]}, 256)
            self.assertTrue(encoded)
            settings.VLLM_MAX_MODEL_LEN = 10
            with self.assertRaises(ContextOverflow):
                encode_image_for_request(image, {"document_type": ["invoice"]}, 256)
        finally:
            settings.VLLM_MAX_MODEL_LEN = original


class _FakePubSub:
    def __init__(self):
        self.channels = []

    async def subscribe(self, *channels):
        self.channels.extend(channels)

    async def listen(self):
        if False:
            yield {}

    async def aclose(self):
        pass


class _FakeAsyncRedis:
    def __init__(self):
        self.hashes = {}
        self.kv = {}
        self.lists = {}
        self.streams = {}
        self.published = []
        self.ttls = {}
        self.xadd_kwargs = []

    async def ping(self):
        return True

    async def expire(self, key, seconds):
        self.ttls[key] = int(seconds)
        return True

    async def hset(self, key, field=None, value=None, mapping=None):
        bucket = self.hashes.setdefault(key, {})
        if mapping:
            for k, v in mapping.items():
                bucket[str(k)] = str(v)
        if field is not None:
            bucket[str(field)] = str(value)
        return 1

    async def hgetall(self, key):
        return dict(self.hashes.get(key, {}))

    async def hlen(self, key):
        return len(self.hashes.get(key, {}))

    async def set(self, key, value, **kwargs):
        self.kv[key] = str(value)
        if "ex" in kwargs and kwargs["ex"] is not None:
            self.ttls[key] = int(kwargs["ex"])
        return True

    async def get(self, key):
        return self.kv.get(key)

    async def rpush(self, key, *values):
        lst = self.lists.setdefault(key, [])
        lst.extend(str(v) for v in values)
        return len(lst)

    async def lrange(self, key, start, end):
        lst = self.lists.get(key, [])
        if end == -1:
            return list(lst[start:])
        return list(lst[start : end + 1])

    async def xadd(self, stream, fields, **kwargs):
        items = self.streams.setdefault(stream, [])
        msg_id = f"{len(items) + 1}-0"
        items.append((msg_id, dict(fields)))
        self.xadd_kwargs.append((stream, dict(kwargs)))
        return msg_id

    async def publish(self, channel, message):
        self.published.append((channel, message))
        return 1

    def pubsub(self):
        return _FakePubSub()

    async def aclose(self):
        pass


def _make_valid_pdf_bytes(pages: int = 1) -> bytes:
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz

    doc = fitz.open()
    for i in range(pages):
        page = doc.new_page(width=595, height=842)
        page.insert_text((72, 72), f"Test page {i + 1}")
    data = doc.tobytes()
    doc.close()
    return data


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.fake_redis = _FakeAsyncRedis()
        app.state.redis = self.fake_redis
        self.auth_headers = {"X-API-Key": settings.API_KEY}

    def test_unauthenticated_requests_are_rejected(self):
        client = TestClient(app)
        self.assertEqual(
            client.post(
                "/process-pdf/",
                data={"template": "janzour"},
                files={"file": ("claim.pdf", b"%PDF-1.4", "application/pdf")},
            ).status_code,
            401,
        )
        self.assertEqual(client.get("/api/jobs/task-123").status_code, 401)
        self.assertEqual(client.get("/api/batches/batch-123").status_code, 401)

    def test_unknown_template_is_rejected(self):
        client = TestClient(app)
        response = client.post(
            "/process-pdf/",
            headers=self.auth_headers,
            data={"template": "missing"},
            files={"file": ("claim.pdf", b"%PDF-1.4", "application/pdf")},
        )
        self.assertEqual(response.status_code, 400)

    def test_jwt_token_exchange_and_bearer_auth(self):
        client = TestClient(app)
        token_resp = client.post("/api/auth/token", headers=self.auth_headers)
        self.assertEqual(token_resp.status_code, 200)
        token = token_resp.json()["access_token"]
        bearer_headers = {"Authorization": f"Bearer {token}"}

        tmpl_resp = client.get("/api/health/templates", headers=bearer_headers)
        self.assertEqual(tmpl_resp.status_code, 200)
        self.assertTrue(tmpl_resp.json()["ok"])

        bad_resp = client.get("/api/health/templates", headers={"Authorization": f"Bearer {token}tampered"})
        self.assertEqual(bad_resp.status_code, 401)

    def test_upload_validation_rejects_invalid_headers_pages_and_size(self):
        client = TestClient(app)
        # Missing %PDF- magic header
        bad_magic = client.post(
            "/process-pdf/",
            headers=self.auth_headers,
            data={"template": "janzour"},
            files={"file": ("claim.pdf", b"NOT-A-PDF", "application/pdf")},
        )
        self.assertEqual(bad_magic.status_code, 400)
        self.assertIn("missing %PDF- header", bad_magic.json()["detail"])

        # Corrupted PDF body
        corrupted = client.post(
            "/process-pdf/",
            headers=self.auth_headers,
            data={"template": "janzour"},
            files={"file": ("claim.pdf", b"%PDF-1.4 corrupted body", "application/pdf")},
        )
        self.assertEqual(corrupted.status_code, 400)

        # Page count limit
        orig_pages = settings.MAX_PDF_PAGES
        try:
            settings.MAX_PDF_PAGES = 1
            two_page_pdf = _make_valid_pdf_bytes(pages=2)
            too_many_pages = client.post(
                "/process-pdf/",
                headers=self.auth_headers,
                data={"template": "janzour"},
                files={"file": ("claim.pdf", two_page_pdf, "application/pdf")},
            )
            self.assertEqual(too_many_pages.status_code, 400)
            self.assertIn("exceeding the maximum", too_many_pages.json()["detail"])
        finally:
            settings.MAX_PDF_PAGES = orig_pages

    def test_job_and_batch_status_endpoints(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            orig_storage = settings.STORAGE_DIR
            settings.STORAGE_DIR = tmpdir
            try:
                client = TestClient(app)
                valid_pdf = _make_valid_pdf_bytes(pages=2)
                upload_resp = client.post(
                    "/process-pdf/",
                    headers=self.auth_headers,
                    data={"template": "janzour"},
                    files={"file": ("claim.pdf", valid_pdf, "application/pdf")},
                )
                self.assertEqual(upload_resp.status_code, 200)
                task_id = upload_resp.json()["task_id"]
                self.assertEqual(upload_resp.json()["page_count"], 2)

                status_resp = client.get(f"/api/jobs/{task_id}", headers=self.auth_headers)
                self.assertEqual(status_resp.status_code, 200)
                self.assertEqual(status_resp.json()["status"], "queued")
                self.assertEqual(status_resp.json()["page_count"], 2)

                # Simulate completed result on disk
                results_dir = Path(tmpdir) / "results"
                results_dir.mkdir(parents=True, exist_ok=True)
                result_file = results_dir / f"{task_id}.json"
                result_payload = {
                    "task_id": task_id,
                    "filename": "claim.pdf",
                    "template": "janzour",
                    "invoices": [{"pages": [1, 2]}],
                }
                result_file.write_text(json.dumps(result_payload), encoding="utf-8")
                self.fake_redis.hashes[f"job:{task_id}"]["status"] = "completed"
                self.fake_redis.hashes[f"job:{task_id}"]["result_path"] = str(result_file)

                done_resp = client.get(f"/api/jobs/{task_id}", headers=self.auth_headers)
                self.assertEqual(done_resp.status_code, 200)
                self.assertEqual(done_resp.json()["status"], "completed")
                self.assertEqual(done_resp.json()["result"]["invoices"], [{"pages": [1, 2]}])

                # Batch upload and status check
                batch_resp = client.post(
                    "/batch-process-pdf/",
                    headers=self.auth_headers,
                    data={"template": "janzour"},
                    files=[
                        ("files", ("a.pdf", _make_valid_pdf_bytes(1), "application/pdf")),
                        ("files", ("b.pdf", _make_valid_pdf_bytes(1), "application/pdf")),
                    ],
                )
                self.assertEqual(batch_resp.status_code, 200)
                batch_items = batch_resp.json()
                self.assertEqual(len(batch_items), 2)
                batch_id = batch_items[0]["batch_id"]

                bstatus_resp = client.get(f"/api/batches/{batch_id}", headers=self.auth_headers)
                self.assertEqual(bstatus_resp.status_code, 200)
                bdata = bstatus_resp.json()
                self.assertEqual(bdata["batch_id"], batch_id)
                self.assertEqual(bdata["total_jobs"], 2)
                self.assertEqual(bdata["pending_jobs"], 2)

                # Phase 2: Verify Redis TTLs and stream maxlen trimming
                self.assertEqual(self.fake_redis.ttls.get(f"job:{task_id}"), settings.TASK_RESULT_EXPIRE_TIME)
                self.assertEqual(self.fake_redis.ttls.get(f"batch:{batch_id}"), settings.TASK_RESULT_EXPIRE_TIME)
                self.assertEqual(self.fake_redis.ttls.get(f"batch:{batch_id}:tasks"), settings.TASK_RESULT_EXPIRE_TIME)
                self.assertEqual(self.fake_redis.ttls.get(f"batch_count:{batch_id}"), settings.TASK_RESULT_EXPIRE_TIME)
                self.assertTrue(
                    all(
                        kw.get("maxlen") == settings.STREAM_MAXLEN and kw.get("approximate") is True
                        for _s, kw in self.fake_redis.xadd_kwargs
                    )
                )
            finally:
                settings.STORAGE_DIR = orig_storage

    def test_query_resolution_guard_does_not_write_tmp_files(self):
        from app.core.extract.client import ExtractError, _prepare_encoded_query

        with tempfile.TemporaryDirectory() as tmpdir:
            tiny_path = Path(tmpdir) / "tiny.png"
            Image.new("RGB", (400, 600), "white").save(tiny_path)
            with self.assertRaises(ExtractError):
                _prepare_encoded_query(
                    str(tiny_path),
                    {"document_type": ["invoice"]},
                    256,
                    None,
                    99999,
                    True,
                )
            self.assertFalse(Path("/tmp/sent_99999.jpg").exists())

    def test_websocket_requires_auth_and_scope(self):
        from starlette.websockets import WebSocketDisconnect

        client = TestClient(app)
        # Unauthenticated WebSocket is rejected with 1008
        with self.assertRaises(WebSocketDisconnect) as ctx:
            with client.websocket_connect("/ws/task-123"):
                pass
        self.assertEqual(ctx.exception.code, 1008)

        # Authenticated but unscoped /ws is rejected with 1008
        with self.assertRaises(WebSocketDisconnect) as ctx2:
            with client.websocket_connect(f"/ws?api_key={settings.API_KEY}"):
                pass
        self.assertEqual(ctx2.exception.code, 1008)


class ParseTests(unittest.TestCase):
    def test_strips_fences_and_thinking(self):
        raw = '<think>draft</think>\n```json\n{"document_type": "invoice"}\n```'
        self.assertEqual(safe_parse_json(raw)["document_type"], "invoice")

    def test_blank_invoice_payload_is_empty(self):
        self.assertTrue(invoice_is_empty({}))
        self.assertTrue(invoice_is_empty(None))
        self.assertTrue(invoice_is_empty({
            "hospital_name": None,
            "sections": [],
            "summary": {"total": 0, "paid": None, "remaining": ""},
        }))
        self.assertTrue(invoice_is_empty({
            "hospital_name": "مستشفى الصفوة الدولي",
            "document_title": "وصفة طبية",
            "sections": [
                {
                    "section_name": "وصفة طبية",
                    "items": [{"code": "IV AMOCLAN", "net_price": 0.0, "patient_share": 0.0, "payer_share": 0.0}],
                    "section_total": {"net_price": 0.0},
                }
            ],
            "summary": {"total": {"value": 0.0, "payer_share": 0.0, "patient_share": 0.0}},
        }))
        self.assertFalse(invoice_is_empty({
            "patient": {"file_number": "450633"},
            "sections": [{"section_name": "تحاليل طبية", "items": [{"code": "A"}]}],
        }))

    def test_massara_invoice_schema_is_json_schema(self):
        invoice = load_registry().get("massara")["invoice"]
        invoice.pop("instructions", None)
        schema = template_to_json_schema(invoice)
        self.assertEqual(schema["type"], "object")
        self.assertEqual(schema["properties"]["sections"]["type"], "array")
        item = schema["properties"]["sections"]["items"]["properties"]["items"]["items"]
        self.assertEqual(item["properties"]["quantity"]["type"], "integer")
        self.assertEqual(item["properties"]["net_price"]["type"], "number")
        self.assertEqual(
            schema["properties"]["summary"]["properties"]["total"]["type"],
            ["string", "number", "null"],
        )
        labels = template_to_json_schema(
            {"document_type": ["inpatient_invoice", "outpatient_invoice", "other_document"]}
        )
        self.assertEqual(
            labels["properties"]["document_type"]["enum"],
            ["inpatient_invoice", "outpatient_invoice", "other_document"],
        )


class ExtractWorkerDispatchTests(unittest.TestCase):
    def test_spawn_skips_already_inflight_message_id(self):
        import asyncio
        from unittest.mock import AsyncMock, patch
        from app.services import extract_worker

        self.assertGreaterEqual(settings.EXTRACT_CLAIM_IDLE_MS, 300_000)

        async def scenario():
            started = asyncio.Event()
            release = asyncio.Event()

            async def fake_process_and_ack(*_args, **_kwargs):
                started.set()
                await release.wait()

            inflight: set[asyncio.Task] = set()
            inflight_ids: set[str] = set()
            sem = asyncio.Semaphore(4)
            with patch.object(extract_worker, "_process_and_ack", side_effect=fake_process_and_ack):
                first = extract_worker._spawn(
                    inflight, inflight_ids, sem, None, None, None, AsyncMock(), "1-0", {}
                )
                self.assertTrue(first)
                await started.wait()
                # Reclaiming the same message_id while still in flight must be ignored.
                dup = extract_worker._spawn(
                    inflight, inflight_ids, sem, None, None, None, AsyncMock(), "1-0", {}
                )
                self.assertFalse(dup)
                self.assertEqual(len(inflight), 1)
                release.set()
                await asyncio.gather(*list(inflight))
                await asyncio.sleep(0)
                self.assertEqual(len(inflight_ids), 0)

        asyncio.run(scenario())

    def test_template_batch_queue_groups_same_template_and_stages(self):
        from collections import Counter
        from app.services.extract_worker import TemplateBatchQueue

        q = TemplateBatchQueue()
        inflight_ids: set[str] = set()
        inflight_by_tpl: Counter[str] = Counter()

        # Interleaved messages across janzour, safwa, and massara.
        self.assertTrue(q.enqueue("1-0", {"template_name": "janzour", "stage": "invoice"}, inflight_ids))
        self.assertTrue(q.enqueue("2-0", {"template_name": "safwa", "stage": "classify"}, inflight_ids))
        self.assertTrue(q.enqueue("3-0", {"template_name": "janzour", "stage": "classify"}, inflight_ids))
        self.assertTrue(q.enqueue("4-0", {"template_name": "massara", "stage": "classify"}, inflight_ids))
        # Duplicate message_id is rejected.
        self.assertFalse(q.enqueue("3-0", {"template_name": "janzour", "stage": "classify"}, inflight_ids))

        # First template is janzour; classify is dispatched before invoice.
        m1 = q.pop_next(inflight_by_tpl)
        self.assertEqual(m1[0], "3-0")
        inflight_by_tpl["janzour"] += 1

        m2 = q.pop_next(inflight_by_tpl)
        self.assertEqual(m2[0], "1-0")
        inflight_by_tpl["janzour"] += 1

        # Follow-up janzour invoice arrives while janzour is active -> dispatched immediately.
        self.assertTrue(q.enqueue("5-0", {"template_name": "janzour", "stage": "invoice"}, inflight_ids))
        m3 = q.pop_next(inflight_by_tpl)
        self.assertEqual(m3[0], "5-0")
        inflight_by_tpl["janzour"] += 1

        # Once janzour has no more queued items, hand over immediately (no tail-drain stall)
        # FIFO to safwa, then massara.
        m4 = q.pop_next(inflight_by_tpl)
        self.assertEqual(m4[0], "2-0")
        m5 = q.pop_next(inflight_by_tpl)
        self.assertEqual(m5[0], "4-0")
        self.assertIsNone(q.pop_next(inflight_by_tpl))


if __name__ == "__main__":
    unittest.main()
