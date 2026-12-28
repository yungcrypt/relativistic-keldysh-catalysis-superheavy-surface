"""Automated 14-test verification suite for Paper X:
Relativistic Keldysh-Newns-Anderson Catalysis & Superheavy Au(111) QED Surface Chemistry."""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import relativistic_keldysh_chem as rkc  # noqa: E402

RES = ROOT / "results"


class TestPaper10RelativisticKeldyshChemistry(unittest.TestCase):
    def test_01_so_kna_matches_generalized_eigenvalue_matrix(self) -> None:
        b = rkc.SpinOrbitBand(-3.56, 4.90, 0.55, 1.00, 1.077)
        m = rkc.verify_so_kna_against_matrix(-4.20, -2.05, 0.14, b, n_band=260)
        self.assertLess(m["abs_err_ev"], 1.5e-3)

    def test_02_so_kna_kramers_kronig_and_zero_uhp_ghosts(self) -> None:
        b = rkc.SpinOrbitBand(-2.25, 5.20, 0.47, 0.90, 1.077)
        kk = rkc.verify_kramers_kronig_numerically(-4.20, -2.20, 0.14, b)
        self.assertLess(kk["mean_kk_err_ev"], 1.0e-2)
        self.assertEqual(kk["uhp_pole_winding"], 0.0)

    def test_03_so_kna_closed_shell_pauli_repulsion_positive(self) -> None:
        b = rkc.SpinOrbitBand(-3.56, 4.90, 0.55, 1.00)
        res = rkc.so_kna_chemisorption_energy(-4.20, -2.00, 0.14, b)
        self.assertGreater(res["e_pauli_ev"], 1.0)
        self.assertGreater(res["e_hyb_ev"], 0.0)

    def test_04_u91_qed_uehling_and_self_energy_benchmark(self) -> None:
        r, w = rkc.make_log_grid(r_min=1e-6, r_max=30.0, n_pts=360)
        bas_s = rkc.build_etg_basis(r, w, -1, n_bas=28)
        vn = rkc.finite_nucleus_coulomb(92, r)
        vu = rkc.uehling_potential_finite_nucleus(92, r)
        vse = rkc.flambaum_ginges_self_energy_potential(92, r, 0)
        wm = rkc.flambaum_ginges_magnetic_potential(92, r)
        e0 = rkc.solve_kappa_dks(bas_s, vn, w, 1)[0]["E_ha"] * rkc.HARTREE_TO_EV
        eu = rkc.solve_kappa_dks(bas_s, vn + vu, w, 1)[0]["E_ha"] * rkc.HARTREE_TO_EV
        es = rkc.solve_kappa_dks(bas_s, vn + vse, w, 1, w_mag=wm)[0]["E_ha"] * rkc.HARTREE_TO_EV
        # Yerokhin & Shabaev (2015) U^91+ 1s: Uehling ~ -93.6 eV, SE ~ +355 eV
        self.assertAlmostEqual(eu - e0, -94.0, delta=3.0)
        self.assertAlmostEqual(es - e0, 345.0, delta=20.0)

    def test_05_exp01_suncat_microscopic_beats_classical_and_scalar(self) -> None:
        d = json.loads((RES / "01_so_kna_validation_and_suncat_derivation.json").read_text())
        s = d["suncat_20_audit"]
        self.assertGreater(s["M4_Classical_plus_SO_KNA_microscopic"]["dBIC_vs_M0"], 12.0)
        self.assertLess(
            s["M4_Classical_plus_SO_KNA_microscopic"]["rms_all20_ev"],
            s["M3_Classical_plus_Scalar_KNA_Pauli"]["rms_all20_ev"],
        )

    def test_06_exp01_ag_au_step_immune_while_open_d_quenches(self) -> None:
        d = json.loads((RES / "01_so_kna_validation_and_suncat_derivation.json").read_text())
        q = {r["pair"]: r["step_quench_211_minus_111_ev"] for r in d["step_edge_quenching"]}
        self.assertLess(abs(q["Ag->Au"]), 0.02)
        self.assertLess(q["Ru->Os"], -0.20)
        self.assertLess(q["Rh->Ir"], -0.10)

    def test_07_exp02_pure_metals_reproduce_3p2_scaling_wall(self) -> None:
        d = json.loads((RES / "02_saa_finite_bandwidth_sabatier_wall.json").read_text())
        pm = d["pure_metal_summary"]
        self.assertAlmostEqual(pm["mean_diff_ev"], 3.25, delta=0.15)
        self.assertLess(pm["std_diff_ev"], 0.12)

    def test_08_exp02_theorem_a_single_site_bound_and_dual_site_break(self) -> None:
        d = json.loads((RES / "02_saa_finite_bandwidth_sabatier_wall.json").read_text())
        ta = d["theorem_a_same_symmetry_bound"]
        self.assertGreaterEqual(ta["n_doublet_resolved_saAs"], 2)
        self.assertGreater(ta["min_pure_elec_diff_ev"], 3.15)
        self.assertLess(ta["min_dual_site_diff_ev"], 3.05)

    def test_09_exp02_theorem_b_asymmetric_co_oh_break_large(self) -> None:
        d = json.loads((RES / "02_saa_finite_bandwidth_sabatier_wall.json").read_text())
        top = d["top8_co_oh_break"][0]
        self.assertGreater(abs(top["co_oh_break_so_ev"]), 0.70)

    def test_10_exp03_superheavy_blind_pb_to_fl_collapse_and_mc_rebound(self) -> None:
        d = json.loads((RES / "03_dks_qed_superheavy_au111_adsorption.json").read_text())
        el = {e["symbol"]: e for e in d["elements"]}
        self.assertGreater(el["Pb"]["dh_au_qed_kj"] - el["Fl"]["dh_au_qed_kj"], 180.0)
        self.assertLess(el["Fl"]["dh_au_qed_kj"], 55.0)
        self.assertGreater(el["Mc"]["dh_au_qed_kj"] - el["Fl"]["dh_au_qed_kj"], 150.0)

    def test_11_exp03_og_polarizability_exceeds_rn_and_blind_rms_tight(self) -> None:
        d = json.loads((RES / "03_dks_qed_superheavy_au111_adsorption.json").read_text())
        el = {e["symbol"]: e for e in d["elements"]}
        self.assertGreater(el["Og"]["dh_au_qed_kj"], el["Rn"]["dh_au_qed_kj"])
        self.assertLess(el["Cn"]["dh_au_qed_kj"], el["Hg"]["dh_au_qed_kj"])
        self.assertLess(d["summary_metrics"]["p7_blind_rms_kjmol"], 40.0)

    def test_12_exp04_lomo_and_bootstrap_confirm_so_kna_advantage(self) -> None:
        d = json.loads((RES / "04_referee_adversarial_audits.json").read_text())
        lomo = d["audit1_lomo_suncat"]
        self.assertLess(lomo["M4_Classical_plus_SO_KNA"]["lomo_rms_ev"], lomo["M0_Classical"]["lomo_rms_ev"])
        self.assertLess(lomo["M4_Classical_plus_SO_KNA"]["lomo_rms_ev"], lomo["M3_Classical_plus_Scalar_KNA"]["lomo_rms_ev"])
        self.assertGreater(d["audit1_bootstrap_so_advantage"]["prob_SO_beats_Classical"], 0.99)

    def test_13_exp04_superheavy_periodic_trends_all_robust(self) -> None:
        d = json.loads((RES / "04_referee_adversarial_audits.json").read_text())
        self.assertTrue(d["audit2_3_superheavy_ablation"]["all_4_periodic_trends_robust"])

    def test_14_vector_pdf_figures_exist_and_nonempty(self) -> None:
        for fn in (
            "fig1_so_kna_suncat_and_step_quenching.pdf",
            "fig2_saa_doublet_fission_and_sabatier_wall.pdf",
            "fig3_dks_qed_superheavy_au111_adsorption.pdf",
        ):
            p = ROOT / "paper" / fn
            self.assertTrue(p.exists(), f"Missing {fn}")
            self.assertGreater(p.stat().st_size, 1500)


if __name__ == "__main__":
    unittest.main()
