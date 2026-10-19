"""Offline checks; no downloads, actual refinement, or running Coot required."""

import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import gemmi
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from density import xray_refinement as refinement

spec = importlib.util.spec_from_file_location("coot_review", ROOT / "scripts/coot/review_refined_site.py")
bridge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bridge)


def make_inputs(project: Path) -> tuple[Path, Path]:
    cache = project / "pdbs/test/2pve"
    cache.mkdir(parents=True)
    structure = gemmi.Structure()
    structure.cell = gemmi.UnitCell(20, 20, 20, 90, 90, 90)
    structure.spacegroup_hm = "P 1"
    model = gemmi.Model("1")
    chain = gemmi.Chain("A")
    residue = gemmi.Residue()
    residue.name = "ZN"
    residue.seqid = gemmi.SeqId(101, " ")
    atom = gemmi.Atom()
    atom.name = "ZN"
    atom.element = gemmi.Element("Zn")
    atom.pos = gemmi.Position(2, 3, 4)
    residue.add_atom(atom)
    chain.add_residue(residue)
    model.add_chain(chain)
    structure.add_model(model)
    document = structure.make_mmcif_document()
    document.sole_block().set_pair("_exptl.method", "'X-RAY DIFFRACTION'")
    model_path = cache / "2pve.cif"
    document.write_file(str(model_path))
    mtz = gemmi.Mtz(with_base=True)
    mtz.spacegroup = gemmi.find_spacegroup_by_name("P 1")
    mtz.set_cell_for_all(structure.cell)
    mtz.add_dataset("observations")
    for name, column_type in (("FP", "F"), ("SIGFP", "Q"), ("FreeR_flag", "I")):
        mtz.add_column(name, column_type)
    mtz.set_data(np.array([[1, 0, 0, 10, 1, 0], [2, 0, 0, 12, 1, 1],
                           [3, 0, 0, 8, 1, 1]], dtype=np.float32))
    mtz.update_reso()
    sf_path = cache / "2pve-sf.cif"
    sf_path.write_text(gemmi.MtzToCif().write_cif_to_string(mtz), encoding="utf-8")
    return model_path, sf_path


def fake_servalcat(command: list[str], **kwargs: object) -> subprocess.CompletedProcess:
    prefix = Path(command[command.index("-o") + 1])
    model = Path(command[command.index("--model") + 1])
    shutil.copy2(model, prefix.with_suffix(".mmcif"))
    mtz = gemmi.read_mtz_file(command[command.index("--hklin") + 1])
    for label, column_type in (("FWT", "F"), ("PHWT", "P"),
                               ("DELFWT", "F"), ("PHDELWT", "P")):
        column = mtz.add_column(label, column_type)
        column.array[:] = 1
    mtz.write_to_file(str(prefix.with_suffix(".mtz")))
    (prefix.parent / "refined_stats.json").write_text('[{"Ncyc": 10}]', encoding="utf-8")
    return subprocess.CompletedProcess(command, 0)


class TestCootRefinement(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.project = Path(self.temporary.name)
        self.inputs = make_inputs(self.project)
        self.run = self.project / "results/run_one"

    def test_cached_end_to_end_preserves_inputs_and_command(self) -> None:
        before = [refinement.file_sha256(path) for path in self.inputs]
        with patch.object(refinement.urllib.request, "urlopen", side_effect=AssertionError("network")), \
                patch.object(refinement.subprocess, "run", side_effect=fake_servalcat) as execute:
            result = refinement.run_refined_review("2PVE", str(self.project), str(self.run), "/1/A/101/ZN")
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["site_position"], [2, 3, 4])
        self.assertEqual(before, [refinement.file_sha256(path) for path in self.inputs])
        command = execute.call_args.args[0]
        self.assertIn("--prefer_intensity", command)
        self.assertEqual(command[command.index("--adp") + 1], "aniso")
        self.assertEqual(command[command.index("--hydrogen") + 1], "all")
        self.assertIn("--hout", command)
        self.assertNotIn("--refine_all_occ", command)
        self.assertEqual(execute.call_args.kwargs["timeout"], 3600)
        self.assertEqual(json.loads((self.run / "review.json").read_text())["status"], "ready")

    def test_failure_is_recorded_and_no_stale_outputs_reused(self) -> None:
        with patch.object(refinement.subprocess, "run", side_effect=subprocess.CalledProcessError(2, ["servalcat"])):
            with self.assertRaises(subprocess.CalledProcessError):
                refinement.run_refined_review("2pve", str(self.project), str(self.run))
        self.assertEqual(json.loads((self.run / "review.json").read_text())["status"], "failed")
        with self.assertRaises(FileExistsError):
            refinement.run_refined_review("2pve", str(self.project), str(self.run))

    def test_success_exit_without_maps_is_failure(self) -> None:
        with patch.object(refinement.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)):
            with self.assertRaises(Exception):
                refinement.run_refined_review("2pve", str(self.project), str(self.run))
        self.assertEqual(json.loads((self.run / "review.json").read_text())["status"], "failed")

    def test_refinement_timeout_is_failure(self) -> None:
        with patch.object(refinement.subprocess, "run", side_effect=subprocess.TimeoutExpired(["servalcat"], 1)):
            with self.assertRaises(subprocess.TimeoutExpired):
                refinement.run_refined_review("2pve", str(self.project), str(self.run))
        self.assertEqual(json.loads((self.run / "review.json").read_text())["status"], "failed")

    def test_bad_accession_rejected_before_writing(self) -> None:
        with self.assertRaises(ValueError):
            refinement.run_refined_review("../escape", str(self.project), str(self.run))
        self.assertFalse(self.run.exists())

    def test_invalid_free_flags_are_not_replaced(self) -> None:
        mtz = refinement.convert_reflections(self.inputs[1], self.project / "input.mtz")
        mtz.column_with_label("FreeR_flag").array[:] = 1
        with self.assertRaisesRegex(ValueError, "Invalid deposited free flags"):
            refinement.check_observation_columns(mtz, True)

    def test_missing_free_flags_are_explicit(self) -> None:
        mtz = refinement.convert_reflections(self.inputs[1], self.project / "input.mtz")
        mtz.remove_column(mtz.column_labels().index("FreeR_flag"))
        _, warnings = refinement.check_observation_columns(mtz, True)
        self.assertIn("R-free", warnings[0])

    def test_non_xray_input_rejected_before_refinement(self) -> None:
        document = gemmi.cif.read(str(self.inputs[0]))
        document.sole_block().set_pair("_exptl.method", "'ELECTRON MICROSCOPY'")
        document.write_file(str(self.inputs[0]))
        with patch.object(refinement.subprocess, "run") as execute:
            with self.assertRaisesRegex(ValueError, "X-ray"):
                refinement.run_refined_review("2pve", str(self.project), str(self.run))
        execute.assert_not_called()

    def test_bridge_removes_wincoot_python_settings(self) -> None:
        with patch.dict(os.environ, {"PYTHONHOME": "C:/WinCoot", "PYTHONPATH": "wrong", "CLIBD_MON": "keep"}):
            environment = bridge.refinement_environment()
        self.assertNotIn("PYTHONHOME", environment)
        self.assertNotIn("PYTHONPATH", environment)
        self.assertEqual(environment["CLIBD_MON"], "keep")
        self.assertTrue(environment["PATH"].startswith(str(bridge.SERVALCAT_PYTHON.parent)))

    def test_coot_loads_matched_pair_and_closes_partial_loads(self) -> None:
        self.run.mkdir(parents=True)
        (self.run / "review.json").write_text(json.dumps({
            "status": "ready", "pdb_id": "2pve", "refined_model": "refined.mmcif",
            "map_mtz": "refined.mtz", "site_position": [2, 3, 4]}), encoding="utf-8")
        coot = unittest.mock.Mock()
        coot.graphics_n_molecules.return_value = 4
        coot.is_valid_map_molecule.side_effect = lambda molecule: int(molecule == 2)
        coot.is_valid_model_molecule.side_effect = lambda molecule: int(molecule == 1)
        coot.handle_read_draw_molecule.return_value = 4
        coot.make_and_draw_map.side_effect = [5, 6]
        with patch.dict(sys.modules, {"coot": coot}):
            self.assertEqual(bridge.open_refined_review(self.run), [4, 5, 6])
        coot.set_rotation_centre.assert_called_once_with(2, 3, 4)
        coot.set_map_displayed.assert_called_once_with(2, 0)
        coot.set_mol_displayed.assert_called_once_with(1, 0)
        self.assertEqual(coot.make_and_draw_map.call_args_list[1].args,
                         ("refined.mtz", "DELFWT", "PHDELWT", "", 0, 1))
        coot.make_and_draw_map.side_effect = [7, -1]
        coot.set_map_displayed.reset_mock()
        coot.set_mol_displayed.reset_mock()
        with patch.dict(sys.modules, {"coot": coot}):
            with self.assertRaises(RuntimeError):
                bridge.open_refined_review(self.run)
        self.assertEqual([call.args[0] for call in coot.close_molecule.call_args_list], [7, 4])
        coot.set_map_displayed.assert_not_called()
        coot.set_mol_displayed.assert_not_called()

    def test_download_is_atomic_and_cached_file_is_not_fetched(self) -> None:
        path = self.project / "download/input.cif"
        with patch.object(refinement.urllib.request, "urlopen", return_value=io.BytesIO(b"data_test\n")) as retrieve:
            refinement.download_if_missing("https://example.invalid/input", path)
            refinement.download_if_missing("https://example.invalid/input", path)
        self.assertEqual(path.read_bytes(), b"data_test\n")
        retrieve.assert_called_once()
        self.assertEqual(list(path.parent.glob("*.download")), [])

    def test_failed_download_does_not_leave_a_cached_input(self) -> None:
        path = self.project / "download/input.cif"
        with patch.object(refinement.urllib.request, "urlopen", side_effect=OSError("HTTP error")):
            with self.assertRaises(OSError):
                refinement.download_if_missing("https://example.invalid/input", path)
        self.assertFalse(path.exists())
        self.assertEqual(list(path.parent.iterdir()), [])

    def test_background_job_waits_for_process_before_loading(self) -> None:
        coot = unittest.mock.Mock()
        glib = unittest.mock.Mock()
        process = unittest.mock.Mock(returncode=0)
        process.poll.side_effect = [None, 0]
        repository = types.ModuleType("gi.repository")
        repository.GLib = glib
        with patch.dict(sys.modules, {"coot": coot, "gi.repository": repository}), \
                patch.object(bridge, "PROJECT_DIRECTORY", self.project), \
                patch.object(bridge.subprocess, "Popen", return_value=process) as launch, \
                patch.object(bridge, "open_refined_review") as load:
            run = Path(bridge.review_refined_site("2PVE", "/1/A/101/ZN", ncycle=5, prefer_intensity=False))
            callback = glib.timeout_add.call_args.args[1]
            self.assertTrue(callback())
            load.assert_not_called()
            self.assertFalse(callback())
            load.assert_called_once_with(run)
        arguments = json.loads(launch.call_args.args[0][-1])
        self.assertEqual(arguments["ncycle"], 5)
        self.assertFalse(arguments["prefer_intensity"])
        self.assertEqual(arguments["site_path"], "/1/A/101/ZN")

    def test_background_failure_never_loads_maps(self) -> None:
        coot = unittest.mock.Mock()
        glib = unittest.mock.Mock()
        repository = types.ModuleType("gi.repository")
        repository.GLib = glib
        process = unittest.mock.Mock(returncode=2)
        process.poll.return_value = 2
        with patch.dict(sys.modules, {"coot": coot, "gi.repository": repository}), \
                patch.object(bridge, "PROJECT_DIRECTORY", self.project), \
                patch.object(bridge.subprocess, "Popen", return_value=process), \
                patch.object(bridge, "open_refined_review") as load:
            bridge.review_refined_site("2pve")
            self.assertFalse(glib.timeout_add.call_args.args[1]())
            load.assert_not_called()
        coot.info_dialog.assert_called_once()


if __name__ == "__main__":
    unittest.main()
