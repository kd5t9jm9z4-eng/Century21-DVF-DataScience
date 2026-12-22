"""Tests de reproductibilite du prototype Century 21."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "src")
)

from prediction import (
    charger_modeles,
    preparer_bien,
    estimer_bien
)


class TestPrediction(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.modele, cls.reference = charger_modeles()

    def verifier_estimation(
        self, type_bien, dep, commune,
        surface, pieces, terrain, dl, ref
    ):
        bien = preparer_bien(
            type_bien, dep, commune,
            surface, pieces, terrain,
            "2025-06-15"
        )

        r = estimer_bien(
            self.modele, self.reference, bien
        )

        self.assertAlmostEqual(
            r["prix_dl"], dl, delta=0.02
        )

        self.assertAlmostEqual(
            r["prix_reference"], ref, delta=0.02
        )

        self.assertGreater(r["prix_dl"], 0)
        self.assertGreater(r["prix_reference"], 0)

        self.assertAlmostEqual(
            r["prix_m2_dl"],
            r["prix_dl"] / surface
        )

        self.assertAlmostEqual(
            r["ecart_pct"],
            100 * (r["prix_dl"] - r["prix_reference"])
            / r["prix_reference"]
        )

    def test_01_puteaux(self):
        self.verifier_estimation(
            "Appartement", "92", "92-062",
            75, 3, None, 446157.04, 525000.00
        )

    def test_02_neuilly(self):
        self.verifier_estimation(
            "Appartement", "92", "92-051",
            100, 4, None, 777660.80, 1133848.31
        )

    def test_03_versailles(self):
        self.verifier_estimation(
            "Maison", "78", "78-646",
            120, 5, 400, 908370.57, 1154400.00
        )

    def test_04_surface_invalide(self):
        with self.assertRaises(ValueError):
            preparer_bien(
                "Appartement", "92", "92-062",
                0, 3, None, "2025-06-15"
            )

    def test_05_date_hors_perimetre(self):
        with self.assertRaises(ValueError):
            preparer_bien(
                "Appartement", "92", "92-062",
                75, 3, None, "2026-06-15"
            )

    def test_06_terrain_manquant(self):
        bien = preparer_bien(
            "Appartement", "92", "92-062",
            75, 3, 0, "2025-06-15"
        )
        self.assertTrue(
            np.isnan(bien["log_terrain"].iloc[0])
        )

    def test_07_pieces_invalides(self):
        bien = preparer_bien(
            "Appartement", "92", "92-062",
            75, 0, None, "2025-06-15"
        )
        self.assertTrue(
            np.isnan(bien["pieces"].iloc[0])
        )

    def test_08_commune_inconnue(self):
        bien = preparer_bien(
            "Appartement", "92", "92-999",
            75, 3, None, "2025-06-15"
        )
        with self.assertRaises(ValueError):
            estimer_bien(
                self.modele, self.reference, bien
            )

    def test_09_localisation_incoherente(self):
        bien = preparer_bien(
            "Appartement", "78", "92-062",
            75, 3, None, "2025-06-15"
        )
        with self.assertRaises(ValueError):
            estimer_bien(
                self.modele, self.reference, bien
            )

    def test_10_reference_locale(self):
        bien = preparer_bien(
            "Appartement", "92", "92-062",
            75, 3, None, "2025-06-15"
        )
        r = estimer_bien(
            self.modele, self.reference, bien
        )
        self.assertEqual(
            r["niveau_reference"],
            "commune+type_bien+tranche_surface"
        )

    def test_11_repli_departemental(self):
        bien = preparer_bien(
            "Appartement", "92", "92-999",
            75, 3, None, "2025-06-15"
        )
        prix, niveaux = self.reference.predict_details(bien)

        self.assertGreater(prix[0], 0)
        self.assertEqual(
            niveaux[0], "departement+type_bien"
        )

    def test_12_repli_global(self):
        bien = preparer_bien(
            "Type inconnu", "99", "99-999",
            75, 3, None, "2025-06-15"
        )
        prix, niveaux = self.reference.predict_details(bien)

        self.assertEqual(niveaux[0], "global")
        self.assertAlmostEqual(
            prix[0],
            self.reference.repli_ * 75
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
